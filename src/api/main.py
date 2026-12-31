import joblib
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="FraudSentinel API")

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

    return {
        "risk_score": risk_score,
        "decision": decision,
        "ml_probability": round(ml_prob, 4),
        "remark_risk": round(remark_risk, 4),
        "reason_codes": reasons[:3],
    }