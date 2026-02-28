import pickle
import pandas as pd

# Load the saved model and scaler
with open('model.pkl', 'rb') as f:    model    = pickle.load(f)
with open('scaler.pkl', 'rb') as f:   scaler   = pickle.load(f)
with open('features.pkl', 'rb') as f: features = pickle.load(f)

print("✅ Model loaded!")
print(f"   Features used: {features}\n")

def predict_patient(patient_data):
    """
    Predict if a patient has diabetes.
    
    Values needed:
    - Pregnancies            : number of times pregnant
    - Glucose                : blood sugar level (mg/dL)
    - BloodPressure          : diastolic blood pressure (mmHg)
    - SkinThickness          : triceps skin fold thickness (mm)
    - Insulin                : 2-hour serum insulin (µU/mL)
    - BMI                    : body mass index
    - DiabetesPedigreeFunction: diabetes history in family (0.0 - 2.5)
    - Age                    : age in years
    """
    df     = pd.DataFrame([patient_data], columns=features)
    scaled = scaler.transform(df)
    pred   = model.predict(scaled)[0]
    prob   = model.predict_proba(scaled)[0][1]

    print("=" * 40)
    print("🩺 PREDICTION RESULT")
    print("=" * 40)
    if pred == 1:
        print(f"🔴 Result  : DIABETIC")
    else:
        print(f"🟢 Result  : NOT DIABETIC")
    print(f"📊 Risk    : {prob*100:.1f}% chance of diabetes")
    print("=" * 40)

# ── Test Patient 1 — High Risk ────────────────────────────
print("\n👤 Patient 1 (High Risk Profile):")
predict_patient({
    'Pregnancies'            : 6,
    'Glucose'                : 148,
    'BloodPressure'          : 72,
    'SkinThickness'          : 35,
    'Insulin'                : 130,
    'BMI'                    : 33.6,
    'DiabetesPedigreeFunction': 0.627,
    'Age'                    : 50
})

# ── Test Patient 2 — Low Risk ─────────────────────────────
print("\n👤 Patient 2 (Low Risk Profile):")
predict_patient({
    'Pregnancies'            : 1,
    'Glucose'                : 85,
    'BloodPressure'          : 66,
    'SkinThickness'          : 29,
    'Insulin'                : 80,
    'BMI'                    : 26.6,
    'DiabetesPedigreeFunction': 0.351,
    'Age'                    : 25
})

# ── Test YOUR OWN values here ─────────────────────────────
print("\n👤 Custom Patient (edit these values!):")
predict_patient({
    'Pregnancies'            : 2,
    'Glucose'                : 120,
    'BloodPressure'          : 70,
    'SkinThickness'          : 25,
    'Insulin'                : 100,
    'BMI'                    : 28.0,
    'DiabetesPedigreeFunction': 0.4,
    'Age'                    : 30
})