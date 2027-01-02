import json
import urllib.request

import pandas as pd
import streamlit as st

API = "http://127.0.0.1:8000/api/v1"


def call_api(path, payload=None):
    data = json.dumps(payload).encode() if payload else None
    request = urllib.request.Request(
        API + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


st.title("FraudSentinel Dashboard")
st.write("Real-time transaction risk scoring")

amount = st.number_input("Transaction Amount", min_value=0.0, value=80000.0)
hour = st.slider("Transaction Hour", 0, 23, 2)
remark = st.text_input("Transaction Remark", "otp batao refund milega")
user_median = st.number_input("User Median Amount", min_value=1.0, value=500.0)
device_new = st.checkbox("New Device", value=True)
txn_count = st.number_input("Transactions in Last 5 Minutes", min_value=0, value=0)

if st.button("Check Risk Score"):
    result = call_api("/score", {
        "amount": amount,
        "hour": hour,
        "remark": remark,
        "user_median": user_median,
        "device_new": device_new,
        "txn_count_5min": int(txn_count),
    })
    st.metric("Risk Score", result["risk_score"])
    st.write("Decision:", result["decision"])
    st.write("ML Probability:", result["ml_probability"])
    st.write("Remark Risk:", result["remark_risk"])
    st.write("Reason Codes:")
    for reason in result["reason_codes"]:
        st.write("-", reason)

st.subheader("Recent Transactions")
try:
    rows = call_api("/transactions")
    st.dataframe(pd.DataFrame(rows))
except Exception:
    st.write("API is not running. Start the server: uvicorn src.api.main:app --reload")