import pandas as pd, json, joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, f1_score
from imblearn.over_sampling import SMOTE

# 1. DATA PROCESSING
df = pd.read_csv("creditcard.csv")
df = df.drop_duplicates()
df = df.fillna(0)
print("Shape:", df.shape)

FEATURES = ["Time"] + [f"V{i}" for i in range(1,29)] + ["Amount"]
X = df[FEATURES]
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 2. SCALING - Only Time & Amount, Only on Train (No Leakage)
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()
X_train_scaled[["Time","Amount"]] = scaler.fit_transform(X_train[["Time","Amount"]])
X_test_scaled[["Time","Amount"]] = scaler.transform(X_test[["Time","Amount"]])

# 3. IMBALANCE - SMOTE Only on Train
sm = SMOTE(random_state=42)
X_train_res, y_train_res = sm.fit_resample(X_train_scaled, y_train)

# 4. MODELS COMPARISON
print("\n--- Logistic Regression ---")
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_res, y_train_res)
print("F1:", f1_score(y_test, lr.predict(X_test_scaled)))

print("\n--- Random Forest ---")
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train_res, y_train_res)
print("F1:", f1_score(y_test, rf.predict(X_test_scaled)))
print(classification_report(y_test, rf.predict(X_test_scaled)))

print("\n--- Isolation Forest ---")
iso = IsolationForest(contamination=0.0017, random_state=42)
iso.fit(X_train_scaled)
pred_iso = (iso.predict(X_test_scaled) == -1).astype(int)
print("F1:", f1_score(y_test, pred_iso))

# 5. SAVE BEST MODEL - Random Forest
joblib.dump(rf, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
with open("feature_columns.json","w") as f:
    json.dump(FEATURES, f)

# 6. SAVE REAL SAMPLES FOR TESTING - Kalpimchina data kadu, nijamaina data
fraud_row = df[df["Class"]==1].iloc[0]
legit_row = df[df["Class"]==0].iloc[0]
susp_row = df[df["Class"]==1].iloc[5]
with open("samples.json","w") as f:
    json.dump({
        "legitimate": {k: float(fraud_row[k]) if k in FEATURES else None for k in FEATURES} if False else legit_row[FEATURES].to_dict(),
        "fraud": fraud_row[FEATURES].to_dict(),
        "suspicious": susp_row[FEATURES].to_dict()
    }, f, indent=2, default=float)

print("\nSaved: model.pkl, scaler.pkl, samples.json - DONE!")
print("Real Fraud Sample Amount:", fraud_row["Amount"])
print("Real Legit Sample Amount:", legit_row["Amount"])