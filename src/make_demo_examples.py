import json
import pandas as pd

df = pd.read_csv("data/raw/creditcard.csv")
df = df.drop_duplicates().sort_values("Time").reset_index(drop=True)
n = len(df)
test = df.iloc[int(n * 0.85):]

fraud = test[test["Class"] == 1].iloc[0]
normal = test[test["Class"] == 0].iloc[0]

for name, row in [("FRAUD", fraud), ("NORMAL", normal)]:
    payload = {
        "amount": float(row["Amount"]),
        "hour": int((row["Time"] // 3600) % 24),
        "remark": "otp batao refund milega" if name == "FRAUD" else "rent bhej diya",
        "user_median": 500,
        "device_new": name == "FRAUD",
        "txn_count_5min": 0,
        "v_features": {f"V{i}": float(row[f"V{i}"]) for i in range(1, 29)},
    }
    print(name)
    print(json.dumps(payload, indent=2))
    print()