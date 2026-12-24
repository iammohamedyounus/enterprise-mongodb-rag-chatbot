import os
from datetime import datetime, timedelta, timezone
import jwt
from dotenv import load_dotenv
from fastapi import Header, HTTPException
from pydantic import BaseModel

load_dotenv()

JWT_SECRET = os.getenv("JWT_SECRET", "dev-secret-change-in-prod")
JWT_ALGORITHM = "HS256"

class UserClaims(BaseModel):
    employee_id: str
    employee_name: str
    role: str          # "employee" | "manager" | "hr_admin"
    department: str

def create_access_token(user: UserClaims, expires_minutes: int = 480) -> str:
    payload = {
        "sub": user.employee_id,
        "name": user.employee_name,
        "role": user.role,
        "dept": user.department,
        "exp": datetime.now(timezone.utc) + timedelta(minutes=expires_minutes),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)

def get_current_user(authorization: str | None = Header(default=None)) -> UserClaims:
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")

    token = authorization.split(" ", 1)[1].strip()
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
        return UserClaims(
            employee_id=payload["sub"],
            employee_name=payload["name"],
            role=payload["role"],
            department=payload["dept"],
        )
    except jwt.ExpiredSignatureError:
        raise HTTPException(status_code=401, detail="Session expired. Please log in again.")
    except jwt.PyJWTError:
        raise HTTPException(status_code=401, detail="Invalid authentication token.")

def enforce_rbac(
    requester: UserClaims,
    requested_employees: list[dict],
    emp_dept_map: dict[str, str],
) -> tuple[bool, list[dict], str]:
    """
    Enforces row-level security before touching MongoDB:
    - If no specific employee is named in the prompt ("my leave balance"),
      automatically scopes the query to the logged-in requester.
    - Blocks unauthorized cross-employee lookups based on role.
    """
    # Default to self when user asks "my attendance" / "my leave balance"
    if not requested_employees:
        return True, [{"employee_id": requester.employee_id, "employee_name": requester.employee_name}], ""

    # HR Admins can query anyone
    if requester.role == "hr_admin":
        return True, requested_employees, ""

    # Regular Employees can ONLY query themselves
    if requester.role == "employee":
        unauthorized = [
            e for e in requested_employees if e["employee_id"] != requester.employee_id
        ]
        if unauthorized:
            names = ", ".join(f"{e['employee_name']} ({e['employee_id']})" for e in unauthorized)
            return (
                False,
                [],
                f"Access Denied: As an employee ({requester.employee_id}), you can only view your own records—not {names}.",
            )
        return True, requested_employees, ""

    # Managers can query themselves + employees in their own department
    if requester.role == "manager":
        unauthorized = []
        for emp in requested_employees:
            target_id = emp["employee_id"]
            if target_id == requester.employee_id:
                continue
            target_dept = emp_dept_map.get(target_id, "")
            if target_dept.lower() != requester.department.lower():
                unauthorized.append(f"{emp['employee_name']} ({target_id} - {target_dept or 'Other Dept'})")
        if unauthorized:
            return (
                False,
                [],
                f"Access Denied: Managers in {requester.department} cannot view records outside their department ({', '.join(unauthorized)}).",
            )
        return True, requested_employees, ""

    return False, [], "Access Denied: Unrecognized role."
