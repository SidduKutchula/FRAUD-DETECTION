import pandas as pd, joblib, json

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")
FEATURES = json.load(open("feature_columns.json"))

# 1. Kotha data chaduvu
df_new = pd.read_csv("new_data.csv")
print("Kotha Data Rows:", len(df_new))

# 2. Columns lekapothe fix cheyyi
for col in FEATURES:
    if col not in df_new.columns:
        df_new[col] = 0
df_new = df_new[FEATURES]

# 3. Same Scaling
df_new[["Time","Amount"]] = scaler.transform(df_new[["Time","Amount"]])

# 4. Predict
probs = model.predict_proba(df_new)[:,1]

# 5. Label pettu
def get_label(p):
    if p >= 0.7: return "Potentially Fraudulent"
    if p >= 0.3: return "Suspicious"
    return "Legitimate"

# 6. Save
out = pd.DataFrame({
    "Fraud_Probability": probs,
    "Result": [get_label(p) for p in probs]
})
out.to_csv("new_predictions.csv", index=False)
print(out["Result"].value_counts())
print("DONE - new_predictions.csv created")