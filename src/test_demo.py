import json
import urllib.request

import pandas as pd

df = pd.read_csv("data/raw/creditcard.csv")
df = df.drop_duplicates().sort_values("Time").reset_index(drop=True)
test = df.iloc[int(len(df) * 0.85):]

cases = [
    ("FRAUD", test[test["Class"] == 1].iloc[0], "otp batao refund milega", True),
    ("NORMAL", test[test["Class"] == 0].iloc[0], "rent bhej diya", False),
]

for name, row, remark, device_new in cases:
    payload = {
        "amount": float(row["Amount"]),
        "hour": int((row["Time"] // 3600) % 24),
        "remark": remark,
        "user_median": 500,
        "device_new": device_new,
        "txn_count_5min": 0,
        "v_features": {f"V{i}": float(row[f"V{i}"]) for i in range(1, 29)},
    }
    request = urllib.request.Request(
        "http://127.0.0.1:8000/api/v1/score",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request) as response:
        result = json.loads(response.read())
    print(name, result)