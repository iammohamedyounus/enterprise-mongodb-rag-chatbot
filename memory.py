from datetime import datetime, timezone
from pymongo.database import Database

FOLLOWUP_CUES = (
    "those", "them", "that day", "that month", "which dates", "what dates",
    "show them", "list them", "details", "what about", "how about",
    "his", "her", "their", "she", "he", "they", "same",
)

def init_session_indexes(db: Database):
    """Creates a 30-minute TTL index so old chat sessions auto-delete cleanly."""
    sessions = db["chat_sessions"]
    sessions.create_index("updated_at", expireAfterSeconds=1800)
    sessions.create_index([("session_id", 1), ("owner_id", 1)], unique=True)

def load_session(db: Database, session_id: str, owner_id: str) -> dict:
    doc = db["chat_sessions"].find_one({"session_id": session_id, "owner_id": owner_id})
    if not doc:
        return {
            "session_id": session_id,
            "owner_id": owner_id,
            "history": [],
            "context": {
                "employees": [],
                "exact_date": None,
                "month_prefix": None,
                "status": None,
            },
        }
    return doc

def merge_followup_entities(question: str, entities: dict, saved_ctx: dict) -> dict:
    """
    If the user asks a follow-up question ('Which dates were those?', 'What about her leave?'),
    carries over missing employee/date/status filters from the previous turn.
    """
    q = question.lower().strip()
    is_followup = any(cue in q for cue in FOLLOWUP_CUES) or len(q.split()) <= 4

    # 1. Carry forward target employee(s) if omitted in a follow-up
    if not entities["employees"] and is_followup and saved_ctx.get("employees"):
        # Only inherit if the user didn't explicitly say "my" / "I"
        if not any(w in f" {q} " for w in (" my ", " me ", " i ", " mine ")):
            entities["employees"] = saved_ctx["employees"]

    # 2. Carry forward date/month if omitted in a follow-up
    if not entities["exact_date"] and not entities["month_prefix"] and is_followup:
        entities["exact_date"] = saved_ctx.get("exact_date")
        entities["month_prefix"] = saved_ctx.get("month_prefix")

    # 3. Carry forward status (e.g., Turn 1: "How many days late?" -> Turn 2: "Which dates were those?")
    if not entities["status"] and is_followup and not entities["is_leave"]:
        if any(w in q for w in ("those", "them", "which dates", "what dates", "list", "show")):
            entities["status"] = saved_ctx.get("status")

    return entities

def save_session_turn(
    db: Database,
    session_id: str,
    owner_id: str,
    user_msg: str,
    bot_reply: str,
    resolved_employees: list[dict],
    entities: dict,
):
    existing = load_session(db, session_id, owner_id)
    history = existing.get("history", [])
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": bot_reply})

    # Keep only the last 6 messages (3 turns) so prompts stay fast and focused
    trimmed_history = history[-6:]

    new_context = {
        "employees": resolved_employees or existing["context"].get("employees", []),
        "exact_date": entities.get("exact_date") or existing["context"].get("exact_date"),
        "month_prefix": entities.get("month_prefix") or existing["context"].get("month_prefix"),
        "status": entities.get("status") or existing["context"].get("status"),
    }

    db["chat_sessions"].update_one(
        {"session_id": session_id, "owner_id": owner_id},
        {
            "$set": {
                "history": trimmed_history,
                "context": new_context,
                "updated_at": datetime.now(timezone.utc),
            }
        },
        upsert=True,
    )
