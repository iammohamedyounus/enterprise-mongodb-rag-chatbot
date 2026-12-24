import re
import time
from collections import defaultdict, deque
from fastapi import HTTPException

MAX_MESSAGE_CHARS = 500
RATE_LIMIT_REQUESTS = 20
RATE_LIMIT_WINDOW_SEC = 60

_BUCKETS: dict[str, deque[float]] = defaultdict(deque)

INJECTION_PATTERNS = (
    r"ignore\s+(all\s+)?(previous|prior)\s+instructions",
    r"system\s+prompt",
    r"reveal\s+(your\s+)?(jwt|secret|env|api\s*key)",
    r"drop\s+collection|delete\s+from|mongo\s*shell",
)

def enforce_rate_limit(user_id: str, limit: int = RATE_LIMIT_REQUESTS, window_sec: int = RATE_LIMIT_WINDOW_SEC):
    now = time.monotonic()
    bucket = _BUCKETS[user_id]
    while bucket and (now - bucket[0]) > window_sec:
        bucket.popleft()
    if len(bucket) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded ({limit} requests per {window_sec}s). Please wait a moment.",
        )
    bucket.append(now)

def sanitize_message(message: str) -> str:
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", message).strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")
    if len(cleaned) > MAX_MESSAGE_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Message too long ({len(cleaned)}/{MAX_MESSAGE_CHARS} characters).",
        )
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, cleaned, re.IGNORECASE):
            raise HTTPException(
                status_code=400,
                detail="Request blocked by security policy.",
            )
    return cleaned
