ENTERPRISE MONGODB RAG & STRUCTURED-QUERY ASSISTANT
=====================================================

1. SYSTEM OVERVIEW
A 100% local, zero-API-cost HR & Attendance assistant built with FastAPI,
MongoDB, ChromaDB, and Ollama (qwen3.5:4b + nomic-embed-text). Combines
deterministic MongoDB queries, vector RAG fallback, JWT/RBAC row-level
security, multi-turn session memory, real-time sync, and numeric verification.

2. ARCHITECTURE & MODULES
  app.py          - FastAPI server: /chat, /auth/demo-login, /health, & audit logger
  auth.py         - JWT authentication + RBAC engine (Employee / Manager / HR Admin)
  memory.py       - MongoDB TTL session store (30-min expiry) + follow-up resolver
  guardrails.py   - Per-user rate limiting (20 req/min), length cap, & injection filter
  ingest.py       - Initial batch indexer (MongoDB -> natural language -> ChromaDB)
  sync_worker.py  - Real-time MongoDB Change Stream listener (with standalone poller)
  index.html      - Frontend chat UI with role switcher, session reset, & source badges
  Dockerfile / docker-compose.yml - Containerized API + sync worker + MongoDB stack

3. SECURITY & ANTI-HALLUCINATION CONTROLS
  - Row-Level RBAC: Employees see self only; Managers see same dept; HR sees all.
  - Read-Only DB Access: Only find() and count_documents() operations allowed.
  - Empty-Result Short-Circuit: Abstains immediately when DB returns 0 records.
  - Post-Answer Digit Verifier: Validates every number/timestamp against raw DB JSON.
  - Audit Trail: Logs all queries, denials, and outcomes to `chat_audit_logs`.

4. QUICK START
  - Local Dev:   uvicorn app:app --reload  (and `python sync_worker.py` in 2nd terminal)
  - Container:   docker compose up -d --build
  - Web UI:      http://127.0.0.1:8000
  - Health API:  http://127.0.0
