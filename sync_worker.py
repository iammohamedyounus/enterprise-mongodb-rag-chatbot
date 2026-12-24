import os
import time
from datetime import datetime, timezone
import chromadb
import ollama
from chromadb.config import Settings
from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.errors import OperationFailure

from ingest import doc_to_text

load_dotenv()

mongo_client = MongoClient(os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017"))
db = mongo_client[os.getenv("MONGO_DB", "attendance_demo")]
state_col = db["sync_worker_state"]

chroma_client = chromadb.PersistentClient(
    path="./chroma_store",
    settings=Settings(anonymized_telemetry=False),
)
vector_col = chroma_client.get_or_create_collection(
    name="mongo_rag",
    metadata={"hnsw:space": "cosine"},
)

TARGET_COLLECTIONS = ["attendance", "leave_balances"]

def upsert_doc_to_chroma(col_name: str, doc: dict):
    vec_id = f"{col_name}_{doc['_id']}"
    text = doc_to_text(doc, col_name)
    emb = ollama.embed(model="nomic-embed-text", input=[text])["embeddings"][0]
    meta = {
        "mongo_id": str(doc["_id"]),
        "collection": col_name,
        "employee_id": str(doc.get("employee_id", "")),
        "employee_name": str(doc.get("employee_name", "")),
        "date": str(doc.get("date", "")),
    }
    vector_col.upsert(ids=[vec_id], documents=[text], embeddings=[emb], metadatas=[meta])
    print(f"[{datetime.now().strftime('%H:%M:%S')}] UPSERTED {vec_id}")

def delete_doc_from_chroma(col_name: str, mongo_id: str):
    vec_id = f"{col_name}_{mongo_id}"
    vector_col.delete(ids=[vec_id])
    print(f"[{datetime.now().strftime('%H:%M:%S')}] DELETED  {vec_id}")

def run_change_stream():
    """Real-time oplog listener for MongoDB Atlas or Replica Sets."""
    saved_state = state_col.find_one({"_id": "resume_token"})
    resume_token = saved_state["token"] if saved_state else None

    pipeline = [{"$match": {"ns.coll": {"$in": TARGET_COLLECTIONS}}}]
    watch_kwargs = {"full_document": "updateLookup"}
    if resume_token:
        watch_kwargs["resume_after"] = resume_token

    print("Starting MongoDB Change Stream listener (real-time mode)...")
    with db.watch(pipeline, **watch_kwargs) as stream:
        for change in stream:
            op = change["operationType"]
            col_name = change["ns"]["coll"]
            doc_id = str(change["documentKey"]["_id"])

            if op in ("insert", "update", "replace") and change.get("fullDocument"):
                upsert_doc_to_chroma(col_name, change["fullDocument"])
            elif op == "delete":
                delete_doc_from_chroma(col_name, doc_id)

            # Persist resume token so restarts never miss an event
            state_col.update_one(
                {"_id": "resume_token"},
                {"$set": {"token": stream.resume_token, "updated_at": datetime.now(timezone.utc)}},
                upsert=True,
            )

def run_standalone_poller(interval_sec: int = 10):
    """Incremental sync fallback for standalone local MongoDB instances."""
    print(f"Standalone MongoDB detected (no replica set). Running incremental poller every {interval_sec}s...")
    known_hashes: dict[str, str] = {}

    # Seed initial state from current MongoDB documents
    for col_name in TARGET_COLLECTIONS:
        for doc in db[col_name].find({}):
            vec_id = f"{col_name}_{doc['_id']}"
            known_hashes[vec_id] = doc_to_text(doc, col_name)

    while True:
        time.sleep(interval_sec)
        current_ids = set()

        for col_name in TARGET_COLLECTIONS:
            for doc in db[col_name].find({}):
                vec_id = f"{col_name}_{doc['_id']}"
                current_ids.add(vec_id)
                new_text = doc_to_text(doc, col_name)

                # Upsert only if new or modified
                if known_hashes.get(vec_id) != new_text:
                    upsert_doc_to_chroma(col_name, doc)
                    known_hashes[vec_id] = new_text

        # Remove vectors for deleted MongoDB records
        deleted_ids = set(known_hashes.keys()) - current_ids
        for vec_id in deleted_ids:
            col_name, mongo_id = vec_id.split("_", 1)
            delete_doc_from_chroma(col_name, mongo_id)
            del known_hashes[vec_id]

if __name__ == "__main__":
    try:
        run_change_stream()
    except OperationFailure as exc:
        if "replica set" in str(exc).lower() or exc.code == 40573:
            run_standalone_poller(interval_sec=10)
        else:
            raise
