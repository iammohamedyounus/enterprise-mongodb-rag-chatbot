import json
import os
import re
from datetime import datetime, timezone
import ollama
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Request, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from auth import UserClaims, create_access_token, enforce_rbac, get_current_user
from memory import init_session_indexes, load_session, merge_followup_entities, save_session_turn

from guardrails import enforce_rate_limit, sanitize_message

load_dotenv()

app = FastAPI(title="Enterprise Attendance DB Assistant")
@app.exception_handler(PyMongoError)
async def mongo_exception_handler(request: Request, exc: PyMongoError):
    print(f"[ERROR] MongoDB failure: {exc}")
    return JSONResponse(
        status_code=503,
        content={"reply": "Database service is temporarily unavailable. Please try again shortly.", "sources": []},
    )

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    print(f"[ERROR] Unexpected server error: {exc}")
    return JSONResponse(
        status_code=500,
        content={"reply": "An unexpected internal error occurred. Please try again.", "sources": []},
    )

mongo_client = MongoClient(os.getenv("MONGO_URI", "mongodb://127.0.0.1:27017"))
db = mongo_client[os.getenv("MONGO_DB", "attendance_demo")]
attendance_col = db["attendance"]
leave_col = db["leave_balances"]
audit_col = db["chat_audit_logs"]

init_session_indexes(db)

ALL_EMPLOYEES: dict[str, dict] = {}
EMP_DEPT_MAP: dict[str, str] = {}

for doc in attendance_col.find({}, {"employee_id": 1, "employee_name": 1, "department": 1}):
    eid = str(doc.get("employee_id", "")).strip().upper()
    ename = str(doc.get("employee_name", "")).strip()
    dept = str(doc.get("department", "")).strip()
    if eid and ename:
        ALL_EMPLOYEES[ename.lower()] = {"employee_id": eid, "employee_name": ename}
        if dept:
            EMP_DEPT_MAP[eid] = dept

for doc in leave_col.find({}, {"employee_id": 1, "employee_name": 1}):
    eid = str(doc.get("employee_id", "")).strip().upper()
    ename = str(doc.get("employee_name", "")).strip()
    if eid and ename and ename.lower() not in ALL_EMPLOYEES:
        ALL_EMPLOYEES[ename.lower()] = {"employee_id": eid, "employee_name": ename}

ID_TO_NAME = {v["employee_id"]: v["employee_name"] for v in ALL_EMPLOYEES.values()}

MONTH_MAP = {
    "jan": "01", "january": "01", "feb": "02", "february": "02",
    "mar": "03", "march": "03", "apr": "04", "april": "04",
    "may": "05", "jun": "06", "june": "06", "jul": "07", "july": "07",
    "aug": "08", "august": "08", "sep": "09", "september": "09",
    "oct": "10", "october": "10", "nov": "11", "november": "11",
    "dec": "12", "december": "12",
}
def refresh_employee_cache_if_needed(text: str):
    """If an ID like EMP099 isn't in memory yet, check MongoDB once so new hires work live."""
    for m in re.finditer(r"\b(emp\d+)\b", text, re.IGNORECASE):
        eid = m.group(1).upper()
        if eid not in ID_TO_NAME:
            doc = attendance_col.find_one({"employee_id": eid}, {"employee_name": 1, "department": 1})
            if doc and doc.get("employee_name"):
                ename = doc["employee_name"].strip()
                ALL_EMPLOYEES[ename.lower()] = {"employee_id": eid, "employee_name": ename}
                ID_TO_NAME[eid] = ename
                if doc.get("department"):
                    EMP_DEPT_MAP[eid] = doc["department"].strip()

def extract_entities(text: str) -> dict:
    q = text.lower()
    matched_employees = []
    seen_ids = set()

    for m in re.finditer(r"\b(emp\d+)\b", q, re.IGNORECASE):
        eid = m.group(1).upper()
        if eid in ID_TO_NAME and eid not in seen_ids:
            seen_ids.add(eid)
            matched_employees.append({"employee_id": eid, "employee_name": ID_TO_NAME[eid]})

    for name_lower, info in ALL_EMPLOYEES.items():
        if re.search(rf"\b{re.escape(name_lower)}\b", q) and info["employee_id"] not in seen_ids:
            seen_ids.add(info["employee_id"])
            matched_employees.append(info)

    exact_date = None
    month_prefix = None
    d_match = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", q)
    if d_match:
        exact_date = d_match.group(1)
    else:
        m_match = re.search(
            r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
            r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{4})\b",
            q,
        )
        if m_match:
            month_prefix = f"{m_match.group(2)}-{MONTH_MAP[m_match.group(1)]}"
        else:
            ym_match = re.search(r"\b(\d{4}-\d{2})\b", q)
            if ym_match:
                month_prefix = ym_match.group(1)

    status = None
    if re.search(r"\bhalf[\s-]?day\b", q):
        status = "Half-Day"
    else:
        for st in ["Absent", "Late", "Present"]:
            if re.search(rf"\b{st.lower()}\b", q):
                status = st
                break

    is_leave = "leave" in q or "balance" in q
    is_count = any(w in q for w in ["how many", "count", "total days", "number of days"])
    mentions_unknown_person = (
        not matched_employees
        and not any(w in q for w in ["my", "me", "i ", "mine", "myself", "his", "her", "their", "she", "he", "they"])
        and bool(re.search(r"\b[A-Z][a-z]+\s+[A-Z][a-z]+\b", text))
    )

    return {
        "employees": matched_employees,
        "exact_date": exact_date,
        "month_prefix": month_prefix,
        "status": status,
        "is_leave": is_leave,
        "is_count": is_count,
        "mentions_unknown_person": mentions_unknown_person,
    }

def verify_answer_numbers(answer: str, records: list[dict], question: str) -> bool:
    allowed_blob = json.dumps(records) + " " + question
    allowed_tokens = set(re.findall(r"\b\d+(?::\d+)*(?:\.\d+)?\b", allowed_blob.replace(",", "")))
    answer_tokens = set(re.findall(r"\b\d+(?::\d+)*(?:\.\d+)?\b", answer.replace(",", "")))
    line_bullets = set(re.findall(r"(?m)^\s*(\d+)\.", answer))
    return len(answer_tokens - allowed_tokens - line_bullets) == 0

def format_clean_records(records: list[dict]) -> str:
    lines = []
    for r in records:
        if "leave_type" in r:
            lines.append(
                f"• {r.get('employee_name')} ({r.get('employee_id')}): "
                f"{r.get('leave_type')} Leave — {r.get('balance')} {r.get('unit', '')}".strip()
            )
        elif "exact_day_count" in r:
            lines.append(
                f"• {r.get('employee_name')} ({r.get('employee_id')}): "
                f"{r.get('exact_day_count')} day(s) ({r.get('status')}) in {r.get('period')}"
            )
        else:
            lines.append(
                f"• {r.get('employee_name')} ({r.get('employee_id')}) on {r.get('date')}: "
                f"{r.get('status')} (In: {r.get('check_in_time')}, Out: {r.get('check_out_time')}, "
                f"Hours: {r.get('work_hours')})"
            )
    return "\n".join(lines)

def log_audit(user: UserClaims, session_id: str, question: str, target_ids: list[str], outcome: str):
    audit_col.insert_one({
        "timestamp": datetime.now(timezone.utc),
        "session_id": session_id,
        "requester_id": user.employee_id,
        "requester_role": user.role,
        "target_ids": target_ids,
        "question": question[:300],
        "outcome": outcome,
    })

class LoginRequest(BaseModel):
    employee_id: str
    role: str = "employee"

class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"

@app.get("/")
def serve_ui():
    return FileResponse("index.html")

@app.get("/health")
def health():
    try:
        mongo_client.admin.command("ping")
        return {"status": "ok", "mongodb": True}
    except Exception:
        return {"status": "degraded", "mongodb": False}


@app.post("/auth/demo-login")
def demo_login(req: LoginRequest):
    eid = req.employee_id.strip().upper()
    ename = ID_TO_NAME.get(eid, "HR Administrator" if req.role == "hr_admin" else eid)
    dept = EMP_DEPT_MAP.get(eid, "Engineering")
    claims = UserClaims(employee_id=eid, employee_name=ename, role=req.role, department=dept)
    return {"access_token": create_access_token(claims), "user": claims.model_dump()}

@app.post("/chat")
def chat(req: ChatRequest, current_user: UserClaims = Depends(get_current_user)):
    enforce_rate_limit(current_user.employee_id)
    clean_msg = sanitize_message(req.message)
    session = load_session(db, req.session_id, current_user.employee_id)
    entities = extract_entities(req.message)

    if entities["mentions_unknown_person"]:
        log_audit(current_user, req.session_id, req.message, [], "NOT_FOUND_UNKNOWN_PERSON")
        return {"reply": "I couldn't find that person in the database.", "sources": [], "verified": True}

    # Merge follow-up context ("Which dates were those?", "What about her leave?")
    entities = merge_followup_entities(req.message, entities, session.get("context", {}))

    # Always re-verify RBAC even when entities were inherited from prior turn
    allowed, authorized_employees, deny_reason = enforce_rbac(
        requester=current_user,
        requested_employees=entities["employees"],
        emp_dept_map=EMP_DEPT_MAP,
    )
    if not allowed:
        target_ids = [e["employee_id"] for e in entities["employees"]]
        log_audit(current_user, req.session_id, req.message, target_ids, "RBAC_DENIED")
        return {"reply": deny_reason, "sources": [], "verified": True}

    records = []
    target_ids = [e["employee_id"] for e in authorized_employees]

    for emp in authorized_employees:
        eid = emp["employee_id"]
        ename = emp["employee_name"]

        if entities["is_leave"]:
            docs = list(leave_col.find({"employee_id": eid}, {"_id": 0}).limit(5))
            records.extend(docs)
        elif entities["is_count"]:
            mongo_filter = {"employee_id": eid}
            if entities["exact_date"]:
                mongo_filter["date"] = entities["exact_date"]
            elif entities["month_prefix"]:
                mongo_filter["date"] = {"$regex": f"^{entities['month_prefix']}"}
            if entities["status"]:
                mongo_filter["status"] = entities["status"]

            total = attendance_col.count_documents(mongo_filter)
            period = entities["exact_date"] or entities["month_prefix"] or "all recorded dates"
            records.append({
                "employee_id": eid,
                "employee_name": ename,
                "period": period,
                "status": entities["status"] or "all statuses",
                "exact_day_count": total,
            })
        else:
            mongo_filter = {"employee_id": eid}
            if entities["exact_date"]:
                mongo_filter["date"] = entities["exact_date"]
            elif entities["month_prefix"]:
                mongo_filter["date"] = {"$regex": f"^{entities['month_prefix']}"}
            if entities["status"]:
                mongo_filter["status"] = entities["status"]

            docs = list(attendance_col.find(mongo_filter, {"_id": 0}).sort("date", 1).limit(15))
            records.extend(docs)

    if not records:
        log_audit(current_user, req.session_id, req.message, target_ids, "EMPTY_DB_RESULT")
        return {"reply": "I couldn't find matching records in the database.", "sources": [], "verified": True}

    # Include recent conversation turns so follow-up phrasing stays natural
    messages = [{"role": "system", "content": "You report verified database facts accurately and concisely."}]
    messages.extend(session.get("history", [])[-4:])

    prompt = (
        f"LOGGED-IN USER: {current_user.employee_name} ({current_user.employee_id}, role: {current_user.role})\n"
        f"CURRENT QUESTION: {req.message}\n\n"
        f"VERIFIED MONGODB DATA:\n{json.dumps(records, indent=2)}\n\n"
        "Answer clearly and concisely using ONLY the verified MongoDB data above. "
        "State exact employee names, employee_id values, dates, times, and numbers verbatim. "
        "Do NOT calculate sums or totals; list each item individually."
    )
    messages.append({"role": "user", "content": prompt})
    try:
        response = ollama.chat(
            model="llama3.2",
            messages=messages,
            options={"temperature": 0.0, "num_predict": 250},
        )
        reply = response["message"].get("content", "").strip()
        verified = bool(reply) and verify_answer_numbers(reply, records, clean_msg)
    except Exception as exc:
        print(f"[WARN] Ollama unavailable, using deterministic fallback: {exc}")
        reply = ""
        verified = False

    if not verified:
        reply = format_clean_records(records)

    # Save turn + resolved context to MongoDB TTL session store (always runs!)
    save_session_turn(db, req.session_id, current_user.employee_id, clean_msg, reply, authorized_employees, entities)
    log_audit(current_user, req.session_id, clean_msg, target_ids, "SUCCESS" if verified else "VERIFIER_FALLBACK")

    sources = list(dict.fromkeys(
        f"{r.get('employee_id', 'DB')} ({r.get('date', r.get('period', 'leave'))})"
        for r in records[:6]
    ))
    return {"reply": reply, "sources": sources, "verified": verified}
