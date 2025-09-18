import pandas as pd
import joblib
scaler = joblib.load("scaler.pkl")
model = joblib.load("fraud_model.pkl")
encoders = joblib.load("encoders.pkl")   
df_new = pd.read_csv("new_data.csv")
for col, encoder in encoders.items():
    if col in df_new.columns:
        try:
            df_new[col] = encoder.transform(df_new[col])
        except ValueError:
            df_new[col] = df_new[col].map(lambda x: encoder.classes_[0] if x not in encoder.classes_ else x)
            df_new[col] = encoder.transform(df_new[col])
df_new = df_new[[col for col in scaler.feature_names_in_ if col in df_new.columns]]
X_new = scaler.transform(df_new)
y_pred = model.predict(X_new)
df_new['Prediction'] = ['Fraud' if p == 1 else 'Legit' for p in y_pred]
print(df_new.head())
