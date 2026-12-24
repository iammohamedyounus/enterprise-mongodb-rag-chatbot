import json
import os
import chromadb
import ollama
from chromadb.config import Settings
from dotenv import load_dotenv
from pymongo import MongoClient

load_dotenv()

mongo_client = MongoClient(
    os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017"),
    serverSelectionTimeoutMS=3000,
)
db = mongo_client[os.getenv("MONGO_DB", "attendance_demo")]

chroma_client = chromadb.PersistentClient(
    path="./chroma_store",
    settings=Settings(anonymized_telemetry=False),
)
vector_col = chroma_client.get_or_create_collection(
    name="mongo_rag",
    metadata={"hnsw:space": "cosine"},
)

def doc_to_text(doc: dict, col_name: str) -> str:
    if col_name == "attendance":
        return (
            f"Attendance record for {doc.get('employee_name')} (ID: {doc.get('employee_id')}), "
            f"Department: {doc.get('department')}. Date: {doc.get('date')} ({doc.get('day_of_week')}). "
            f"Status: {doc.get('status')}. Scheduled start: {doc.get('scheduled_start')}, "
            f"Check-in: {doc.get('check_in_time')}, Check-out: {doc.get('check_out_time')}. "
            f"Work hours: {doc.get('work_hours')}, Late minutes: {doc.get('late_minutes')}, "
            f"Commute: {doc.get('commute_dist_km')} km, Device: {doc.get('punch_device')}, "
            f"Geofence verified: {doc.get('geofence_verified')}."
        )
    if col_name == "leave_balances":
        details = ", ".join(
            f"{k}: {v}" for k, v in doc.items() if k not in ("_id", "employee_id", "employee_name")
        )
        return (
            f"Leave balance record for {doc.get('employee_name')} "
            f"(ID: {doc.get('employee_id')}): {details}."
        )
    return json.dumps({k: str(v) for k, v in doc.items() if k != "_id"}, ensure_ascii=False)

def sync_all():
    collections = ["attendance", "leave_balances"]
    batch_size = 100

    for col_name in collections:
        col = db[col_name]
        docs = list(col.find({}).limit(5000))
        print(f"Found {len(docs)} documents in {db.name}.{col_name}")

        for i in range(0, len(docs), batch_size):
            batch = docs[i : i + batch_size]
            ids = [f"{col_name}_{d['_id']}" for d in batch]
            texts = [doc_to_text(d, col_name) for d in batch]
            metadatas = [
                {
                    "mongo_id": str(d["_id"]),
                    "collection": col_name,
                    "employee_id": str(d.get("employee_id", "")),
                    "employee_name": str(d.get("employee_name", "")),
                    "date": str(d.get("date", "")),
                }
                for d in batch
            ]

            embeddings = ollama.embed(model="nomic-embed-text", input=texts)["embeddings"]
            vector_col.upsert(ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas)
            print(f"  [{col_name}] Indexed {min(i + batch_size, len(docs))}/{len(docs)}")

    print(f"Total vectors in ChromaDB: {vector_col.count()}")

if __name__ == "__main__":
    sync_all()
