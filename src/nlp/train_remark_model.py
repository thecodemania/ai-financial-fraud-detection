import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

df = pd.read_csv("data/remarks.csv")
print(df["label"].value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    df["remark"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("clf", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("accuracy:", accuracy_score(y_test, pred))
print(classification_report(y_test, pred, target_names=["normal", "scam"]))

joblib.dump(model, "artifacts/remark_model.joblib")

examples = [
    "otp batao refund milega",
    "mummy ko paise bheje",
    "link kholo cashback pao",
    "rent bhej diya bhai",
    "kyc nahi kiya to account band",
]
for text in examples:
    prob = model.predict_proba([text])[0][1]
    print(f"{prob:.2f}  {text}")