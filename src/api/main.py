import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from src.db.database import FeedbackRecord, SessionLocal, TransactionRecord, init_db

init_db()

app = FastAPI(title="FraudSentinel API")
from fastapi.middleware.cors import CORSMiddleware

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

saved = joblib.load("artifacts/fraud_model.joblib")
ml_model = saved["model"]
features = saved["features"]
remark_model = joblib.load("artifacts/remark_model.joblib")


class Transaction(BaseModel):
    amount: float
    hour: int = 12
    remark: str = ""
    user_median: float = 500
    device_new: bool = False
    txn_count_5min: int = 0
    v_features: dict = {}


@app.get("/api/v1/health")
def health():
    return {"status": "ok"}


@app.post("/api/v1/score")
def score(txn: Transaction):
    row = {f: txn.v_features.get(f, 0.0) for f in features}
    row["Amount_log"] = np.log1p(txn.amount)
    row["Hour"] = txn.hour
    X = [[row[f] for f in features]]
    ml_prob = float(ml_model.predict_proba(X)[0][1])

    if txn.remark.strip():
        remark_risk = float(remark_model.predict_proba([txn.remark])[0][1])
    else:
        remark_risk = 0.0

    final = 0.85 * ml_prob + 0.15 * remark_risk
    risk_score = round(final * 100)

    reasons = []
    if txn.amount > 20 * txn.user_median:
        reasons.append("Amount is more than 20x your usual median")
    elif txn.amount > 5 * txn.user_median:
        reasons.append("Amount is more than 5x your usual median")
    if remark_risk > 0.5:
        reasons.append("Remark matches scam pattern")
    if txn.device_new:
        reasons.append("Transaction from a new device")
    if txn.txn_count_5min > 10:
        reasons.append("Too many transactions in 5 minutes")
    if txn.hour < 5:
        reasons.append("Unusual transaction time")

    hard_block = (
        txn.txn_count_5min > 10
        or (txn.amount > 20 * txn.user_median and txn.device_new)
    )

    if hard_block or risk_score >= 85:
        decision = "DECLINE_AND_REVIEW"
    elif risk_score >= 50:
        decision = "STEP_UP_OTP"
    else:
        decision = "APPROVE"

    db = SessionLocal()
    record = TransactionRecord(
    amount=txn.amount,
    hour=txn.hour,
    remark=txn.remark,
    device_new=txn.device_new,
    risk_score=risk_score,
    decision=decision,
    ml_probability=round(ml_prob, 4),
    remark_risk=round(remark_risk, 4),
    reason_codes=reasons[:3],
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    txn_id = record.id
    db.close()

    return {
    
        "transaction_id": txn_id,
        # "risk_score": risk_score,
        "risk_score": risk_score,
        "decision": decision,
        "ml_probability": round(ml_prob, 4),
        "remark_risk": round(remark_risk, 4),
        "reason_codes": reasons[:3],
    }

@app.get("/api/v1/transactions")
def list_transactions(limit: int = 20):
    db = SessionLocal()
    rows = (
        db.query(TransactionRecord)
        .order_by(TransactionRecord.id.desc())
        .limit(limit)
        .all()
    )
    db.close()
    return [
        {
            "id": r.id,
            "amount": r.amount,
            "remark": r.remark,
            "risk_score": r.risk_score,
            "decision": r.decision,
            "reason_codes": r.reason_codes,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in rows
    ]


class Feedback(BaseModel):
    transaction_id: int
    analyst_decision: str
    note: str = ""


@app.post("/api/v1/feedback")
def add_feedback(feedback: Feedback):
    db = SessionLocal()
    record = FeedbackRecord(
        transaction_id=feedback.transaction_id,
        analyst_decision=feedback.analyst_decision,
        note=feedback.note,
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    feedback_id = record.id
    db.close()
    return {"feedback_id": feedback_id, "status": "saved"}

import hashlib
import secrets

from fastapi import HTTPException
from src.db.database import UserRecord


def hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt.encode(), 100_000
    ).hex()
    return f"{salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    salt, digest = stored.split("$", 1)
    check = hashlib.pbkdf2_hmac(
        "sha256", password.encode(), salt.encode(), 100_000
    ).hex()
    return secrets.compare_digest(check, digest)


class RegisterRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


@app.post("/api/v1/register")
def register(payload: RegisterRequest):
    db = SessionLocal()
    existing = db.query(UserRecord).filter(UserRecord.email == payload.email).first()
    if existing:
        db.close()
        raise HTTPException(status_code=400, detail="Email already registered")
    user = UserRecord(
        name=payload.name,
        email=payload.email,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    db.close()
    return {"id": user.id, "name": user.name, "email": user.email}


@app.post("/api/v1/login")
def login(payload: LoginRequest):
    db = SessionLocal()
    user = db.query(UserRecord).filter(UserRecord.email == payload.email).first()
    db.close()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Invalid email or password")
    return {"id": user.id, "name": user.name, "email": user.email}
from datetime import datetime, timedelta


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    email: str
    reset_code: str
    new_password: str


@app.post("/api/v1/forgot-password")
def forgot_password(payload: ForgotPasswordRequest):
    db = SessionLocal()
    user = db.query(UserRecord).filter(UserRecord.email == payload.email).first()
    if not user:
        db.close()
        raise HTTPException(status_code=404, detail="No account found with this email")
    reset_code = secrets.token_hex(3).upper()
    user.reset_token_hash = hashlib.sha256(reset_code.encode()).hexdigest()
    user.reset_expires_at = datetime.utcnow() + timedelta(minutes=15)
    db.commit()
    db.close()
    # Demo only: in production this code is sent by email.
    return {"message": "Reset code generated", "demo_reset_code": reset_code}


@app.post("/api/v1/reset-password")
def reset_password(payload: ResetPasswordRequest):
    db = SessionLocal()
    user = db.query(UserRecord).filter(UserRecord.email == payload.email).first()
    if not user or not user.reset_token_hash:
        db.close()
        raise HTTPException(status_code=400, detail="Invalid or expired reset code")
    code_hash = hashlib.sha256(payload.reset_code.strip().upper().encode()).hexdigest()
    if not secrets.compare_digest(code_hash, user.reset_token_hash):
        db.close()
        raise HTTPException(status_code=400, detail="Invalid or expired reset code")
    if user.reset_expires_at and datetime.utcnow() > user.reset_expires_at:
        db.close()
        raise HTTPException(status_code=400, detail="Reset code has expired")
    user.password_hash = hash_password(payload.new_password)
    user.reset_token_hash = None
    user.reset_expires_at = None
    db.commit()
    db.close()
    return {"message": "Password updated. Please sign in."}