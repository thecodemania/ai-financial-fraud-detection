import json
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

df = pd.read_csv("data/raw/creditcard.csv")
df = df.drop_duplicates().sort_values("Time").reset_index(drop=True)

df["Amount_log"] = np.log1p(df["Amount"])
df["Hour"] = (df["Time"] // 3600) % 24
features = [f"V{i}" for i in range(1, 29)] + ["Amount_log", "Hour"]

n = len(df)
train = df.iloc[: int(n * 0.70)]
valid = df.iloc[int(n * 0.70): int(n * 0.85)]
test = df.iloc[int(n * 0.85):]
print("fraud counts:", train["Class"].sum(), valid["Class"].sum(), test["Class"].sum())

neg, pos = (train["Class"] == 0).sum(), (train["Class"] == 1).sum()
model = LGBMClassifier(n_estimators=500, learning_rate=0.05, num_leaves=31,
                       random_state=42 , verbose=-1)
model.fit(train[features], train["Class"])

valid_prob = model.predict_proba(valid[features])[:, 1]
thresholds = np.linspace(0.05, 0.95, 91)
best_t, best_f1 = 0.5, 0
for t in thresholds:
    pred = (valid_prob >= t).astype(int)
    tp = ((pred == 1) & (valid["Class"] == 1)).sum()
    fp = ((pred == 1) & (valid["Class"] == 0)).sum()
    fn = ((pred == 0) & (valid["Class"] == 1)).sum()
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    if f1 > best_f1:
        best_t, best_f1 = t, f1

test_prob = model.predict_proba(test[features])[:, 1]
test_pred = (test_prob >= best_t).astype(int)
tn, fp, fn, tp = confusion_matrix(test["Class"], test_pred).ravel()
metrics = {
    "pr_auc": round(float(average_precision_score(test["Class"], test_prob)), 4),
    "roc_auc": round(float(roc_auc_score(test["Class"], test_prob)), 4),
    "precision": round(float(tp / (tp + fp)), 4),
    "recall": round(float(tp / (tp + fn)), 4),
    "threshold": round(float(best_t), 2),
    "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
}
print(metrics)
joblib.dump({"model": model, "features": features, "threshold": float(best_t)},
            "artifacts/fraud_model.joblib")
with open("artifacts/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)