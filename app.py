import streamlit as st
import pickle
import pandas as pd
import numpy as np
import re, os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from PIL import Image

# ══════════════════════════════════════════════════════════
# Page Config
# ══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Medical AI Analyzer",
    page_icon="🏥",
    layout="wide"
)

# ══════════════════════════════════════════════════════════
# Load Models
# ══════════════════════════════════════════════════════════
@st.cache_resource
def load_diabetes_assets():
    try:
        with open('model.pkl',   'rb') as f: model    = pickle.load(f)
        with open('scaler.pkl',  'rb') as f: scaler   = pickle.load(f)
        with open('features.pkl','rb') as f: feats    = pickle.load(f)
        return model, scaler, feats
    except Exception:
        if not os.path.exists('diabetes_clean.csv'):
            raise
        from sklearn.model_selection import train_test_split
        from sklearn.preprocessing import StandardScaler
        from sklearn.ensemble import RandomForestClassifier

        df = pd.read_csv('diabetes_clean.csv')
        X = df.drop('Outcome', axis=1)
        y = df['Outcome']
        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train_sc, y_train)
        return model, scaler, X.columns.tolist()

@st.cache_resource
def load_ecg_assets():
    if not (os.path.exists('ecg_model.pkl') and os.path.exists('ecg_scaler.pkl')):
        return None, None, "missing"
    try:
        with open('ecg_model.pkl',  'rb') as f: model  = pickle.load(f)
        with open('ecg_scaler.pkl', 'rb') as f: scaler = pickle.load(f)
        return model, scaler, None
    except Exception as exc:
        return None, None, str(exc)

diabetes_model, diabetes_scaler, features = load_diabetes_assets()
ecg_model, ecg_scaler, ecg_load_error = load_ecg_assets()
ecg_ready = ecg_model is not None and ecg_scaler is not None

st.title("🏥 Medical AI Analyzer")
st.markdown("AI-powered **Diabetes Risk** and **ECG Heart Analysis**")
st.divider()

tab1, tab2 = st.tabs(["🩺 Diabetes Predictor", "❤️ ECG Heart Analyzer"])

# ══════════════════════════════════════════════════════════
# TAB 1 — DIABETES
# ══════════════════════════════════════════════════════════
with tab1:
    st.subheader("🩺 Diabetes Risk Predictor")

    # ── Report Upload ─────────────────────────────────────
    with st.expander("📄 Upload Patient Report to Auto-fill (TXT or PDF)"):
        uploaded = st.file_uploader("Upload report",
                                    type=["txt","pdf"],
                                    key="diabetes_upload")

        defaults = {'Pregnancies':1,'Glucose':110,'BloodPressure':70,
                    'SkinThickness':20,'Insulin':80,'BMI':25.0,
                    'DiabetesPedigreeFunction':0.3,'Age':25}

        if uploaded:
            text = ""
            suffix = uploaded.name.split(".")[-1].lower()

            if suffix == "txt":
                text = uploaded.read().decode("utf-8")
            elif suffix == "pdf":
                try:
                    import fitz, tempfile
                    with tempfile.NamedTemporaryFile(delete=False,
                                                    suffix=".pdf") as tmp:
                        tmp.write(uploaded.read())
                        tmp_path = tmp.name
                    doc = fitz.open(tmp_path)
                    for page in doc: text += page.get_text()
                    os.unlink(tmp_path)
                except:
                    st.error("Install pymupdf: pip install pymupdf")

            if text.strip():
                st.text_area("📃 Extracted text (verify this is correct):",
                             text[:1000], height=150)

                def pv(t, patterns, default):
                    for p in patterns:
                        m = re.search(p, t, re.IGNORECASE)
                        if m:
                            try: return float(m.group(1))
                            except: pass
                    return default

                found = {
                    'Pregnancies':   pv(text,[r'pregnanc\w*\D+(\d+)',r'gravida\D+(\d+)'],None),
                    'Glucose':       pv(text,[r'glucose\D+(\d+\.?\d*)',r'blood\s*sugar\D+(\d+\.?\d*)',r'fbs\D+(\d+\.?\d*)'],None),
                    'BloodPressure': pv(text,[r'bp\D+(\d+)',r'blood\s*pressure\D+(\d+)',r'diastolic\D+(\d+)'],None),
                    'SkinThickness': pv(text,[r'skin\s*thickness\D+(\d+\.?\d*)',r'triceps\D+(\d+\.?\d*)'],None),
                    'Insulin':       pv(text,[r'insulin\D+(\d+\.?\d*)',r'serum\s*insulin\D+(\d+\.?\d*)'],None),
                    'BMI':           pv(text,[r'bmi\D+(\d+\.?\d*)',r'body\s*mass\s*index\D+(\d+\.?\d*)'],None),
                    'DiabetesPedigreeFunction': pv(text,[r'pedigree\D+(\d+\.?\d*)',r'dpf\D+(\d+\.?\d*)'],None),
                    'Age':           pv(text,[r'\bage\D+(\d+)',r'(\d+)\s*years?\s*old'],None),
                }

                # Show what was found
                st.markdown("**🔍 Values found in report:**")
                cols = st.columns(4)
                found_any = False
                for i, (k, v) in enumerate(found.items()):
                    with cols[i % 4]:
                        if v is not None:
                            st.success(f"✅ {k}: **{v}**")
                            defaults[k] = v
                            found_any = True
                        else:
                            st.warning(f"❓ {k}: not found")

                if not found_any:
                    st.error("❌ Could not find any medical values. Check the report format.")
                else:
                    st.info(f"✅ Found {sum(1 for v in found.values() if v)} values — fields auto-filled below!")

    # ── Input Fields ──────────────────────────────────────
    st.subheader("👤 Patient Details")
    st.caption("Review and adjust values if needed")

    c1, c2 = st.columns(2)
    with c1:
        preg = st.number_input("🤰 Pregnancies",         0,  20,  int(defaults['Pregnancies']))
        gluc = st.number_input("🩸 Glucose (mg/dL)",     0,  300, int(defaults['Glucose']),
                               help="Normal fasting: 70-100 mg/dL")
        bp   = st.number_input("💓 Blood Pressure (mmHg)",0, 150, int(defaults['BloodPressure']),
                               help="Normal diastolic: 60-80 mmHg")
        skin = st.number_input("📏 Skin Thickness (mm)", 0,  100, int(defaults['SkinThickness']))
    with c2:
        ins  = st.number_input("💉 Insulin (µU/mL)",     0,  900, int(defaults['Insulin']),
                               help="Normal: 16-166 µU/mL")
        bmi  = st.number_input("⚖️ BMI",                0.0, 70.0,float(defaults['BMI']),   step=0.1,
                               help="Normal: 18.5-24.9")
        dpf  = st.number_input("🧬 Diabetes Pedigree",  0.0, 3.0, float(defaults['DiabetesPedigreeFunction']), step=0.01,
                               help="Family history score: 0.0-2.5")
        age  = st.number_input("🎂 Age",                 1,  120, int(defaults['Age']))

    st.divider()

    if st.button("🔍 Predict Diabetes Risk", use_container_width=True, key="predict_diabetes"):
        patient = {'Pregnancies':preg,'Glucose':gluc,'BloodPressure':bp,
                   'SkinThickness':skin,'Insulin':ins,'BMI':bmi,
                   'DiabetesPedigreeFunction':dpf,'Age':age}

        df     = pd.DataFrame([patient], columns=features)
        scaled = diabetes_scaler.transform(df)
        pred   = diabetes_model.predict(scaled)[0]
        prob   = diabetes_model.predict_proba(scaled)[0][1]
        risk   = prob * 100

        st.subheader("📊 Result")
        col_r, col_m = st.columns([2, 1])

        with col_r:
            if pred == 1:
                st.error(f"🔴 **DIABETIC** — High likelihood of diabetes")
            else:
                st.success(f"🟢 **NOT DIABETIC** — Low likelihood of diabetes")

            st.progress(int(risk))

            if risk < 30:
                st.info("✅ **Low Risk (< 30%)** — Keep up healthy habits!")
            elif risk < 60:
                st.warning("⚠️ **Moderate Risk (30-60%)** — Consider a doctor visit")
            else:
                st.error("🚨 **High Risk (> 60%)** — Please consult a doctor immediately")

        with col_m:
            st.metric("Risk Score", f"{risk:.1f}%")
            st.metric("Confidence", f"{max(prob,1-prob)*100:.1f}%")

        # What's driving the risk
        st.divider()
        st.markdown("**🔍 Key Risk Factors:**")
        risk_factors = []
        if gluc > 125:  risk_factors.append(f"🔴 Glucose is HIGH ({gluc} mg/dL, normal < 100)")
        if bmi > 30:    risk_factors.append(f"🔴 BMI is HIGH ({bmi}, normal 18.5-24.9)")
        if age > 45:    risk_factors.append(f"🟡 Age risk factor ({age} years)")
        if ins > 166:   risk_factors.append(f"🔴 Insulin is HIGH ({ins} µU/mL)")
        if dpf > 0.5:   risk_factors.append(f"🟡 Family history risk (DPF: {dpf})")
        if bp > 90:     risk_factors.append(f"🟡 Blood pressure elevated ({bp} mmHg)")

        if risk_factors:
            for rf in risk_factors: st.write(rf)
        else:
            st.write("🟢 All values appear within normal ranges")

# ══════════════════════════════════════════════════════════
# TAB 2 — ECG
# ══════════════════════════════════════════════════════════
with tab2:
    st.subheader("❤️ ECG Heart Analyzer")
    st.markdown("Upload an ECG image from a **hospital report or printout**")

    if not ecg_ready:
        if ecg_load_error and ecg_load_error != "missing":
            st.error(f"⚠️ Failed to load ECG model (`{ecg_load_error}`). Ensure `scikit-learn==1.8.0` is installed or re-run `python train_ecg.py`.")
        else:
            st.warning("⏳ ECG model not ready. Run `python train_ecg.py` first!")
        st.stop()

    ECG_CLASSES = {
        0: ("Normal Sinus Rhythm",         "🟢", "green",  "Normal"),
        1: ("Supraventricular / SVT",      "🟡", "orange", "Abnormal"),
        2: ("Ventricular Arrhythmia (PVC)","🔴", "red",    "Abnormal"),
        3: ("Fusion Beat",                 "🟠", "orange", "Abnormal"),
        4: ("Unclassifiable Beat",         "⚪", "gray",   "Unclear"),
    }

    # ── Tips ──────────────────────────────────────────────
    with st.expander("📋 Tips for best results"):
        st.markdown("""
        **For accurate ECG analysis:**
        - Use a **clear, high-resolution** scan or photo
        - The ECG strip should be on a **white or light background**
        - Capture a **single lead** (one horizontal strip) if possible
        - Avoid blurry, dark, or angled photos
        - Standard **12-lead ECG printouts** work well

        **What the AI detects:**
        - 🟢 Normal sinus rhythm
        - 🟡 Supraventricular tachycardia (SVT)
        - 🔴 Premature ventricular contractions (PVC)
        - 🟠 Fusion beats
        - ⚪ Unclassifiable patterns
        """)

    # ── Upload ────────────────────────────────────────────
    ecg_file = st.file_uploader(
        "📁 Upload ECG image (JPG or PNG)",
        type=["png", "jpg", "jpeg"],
        key="ecg_upload"
    )

    if ecg_file:
        from ecg_image_processor import (extract_ecg_signal_from_image,
                                          validate_ecg_image,
                                          analyze_ecg_features)

        # Show uploaded image
        st.image(ecg_file, caption="Uploaded ECG Image", use_column_width=True)

        # ── Validate ──────────────────────────────────────
        with st.spinner("🔍 Validating ECG image..."):
            is_valid, reason = validate_ecg_image(ecg_file)

        if not is_valid:
            st.error(f"❌ **Invalid ECG image:** {reason}")
            st.markdown("""
            **Please make sure you upload:**
            - A real ECG printout or scan
            - A landscape/horizontal image
            - Clear black lines on white/light background
            """)
            st.stop()

        st.success(f"✅ {reason}")

        # ── Extract Signal ────────────────────────────────
        with st.spinner("📈 Extracting ECG signal from image..."):
            signal, binary = extract_ecg_signal_from_image(ecg_file)

        # ── Plot extracted signal ─────────────────────────
        st.subheader("📈 Extracted ECG Signal")
        fig, axes = plt.subplots(1, 2, figsize=(14, 3))

        axes[0].imshow(binary, cmap='gray')
        axes[0].set_title('Processed ECG Image')
        axes[0].axis('off')

        axes[1].plot(signal, color='crimson', linewidth=1.5)
        axes[1].set_title('Extracted Signal Waveform')
        axes[1].set_xlabel('Sample Points')
        axes[1].set_ylabel('Amplitude')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # ── Analyze Features ──────────────────────────────
        features_ecg = analyze_ecg_features(signal)

        # ── Show heart metrics ────────────────────────────
        st.subheader("📊 Signal Measurements")
        m1, m2, m3, m4 = st.columns(4)

        hr = features_ecg['heart_rate']
        with m1:
            hr_status = "Normal" if 60 <= hr <= 100 else ("High ⚠️" if hr > 100 else "Low ⚠️")
            st.metric("❤️ Heart Rate", f"{hr} BPM" if hr > 0 else "N/A", hr_status)
        with m2:
            st.metric("🔺 Peaks Found", features_ecg['num_peaks'])
        with m3:
            rrv = features_ecg['rr_variability']
            st.metric("📏 RR Variability", f"{rrv:.2f}")
        with m4:
            st.metric("📊 Max Amplitude", f"{features_ecg['max_amplitude']:.3f}")

        # ── Predict ───────────────────────────────────────
        st.divider()
        if st.button("❤️ Analyze ECG for Heart Conditions",
                     use_container_width=True, key="analyze_ecg"):

            signal_sc = ecg_scaler.transform(signal.reshape(1, -1))
            pred      = ecg_model.predict(signal_sc)[0]
            probs     = ecg_model.predict_proba(signal_sc)[0]

            label, emoji, color, status = ECG_CLASSES[pred]
            confidence = probs[pred] * 100

            st.subheader("🫀 ECG Diagnosis Result")

            # Main result
            if pred == 0:
                st.success(f"{emoji} **{label}**")
                st.markdown("✅ No abnormal patterns detected in this ECG.")
            elif pred in [1, 3]:
                st.warning(f"{emoji} **{label}** detected")
                st.markdown("⚠️ Abnormal rhythm pattern found. **Consult a cardiologist.**")
            elif pred == 2:
                st.error(f"{emoji} **{label}** detected")
                st.markdown("🚨 Serious abnormal pattern found. **Seek medical attention.**")
            else:
                st.info(f"{emoji} **{label}**")
                st.markdown("ℹ️ Pattern unclear. Manual ECG review recommended.")

            # Confidence
            st.metric("Model Confidence", f"{confidence:.1f}%")

            # All probabilities
            st.markdown("**📊 Condition Probabilities:**")
            prob_data = pd.DataFrame({
                'Condition': [ECG_CLASSES[i][0] for i in range(5)],
                'Probability': [f"{p*100:.1f}%" for p in probs],
                'Raw': probs
            })

            for _, row in prob_data.iterrows():
                ca, cb = st.columns([4, 6])
                with ca: st.write(f"{ECG_CLASSES[list(prob_data['Condition']).index(row['Condition'])][1]} {row['Condition']}")
                with cb: st.progress(float(row['Raw']))

            # Clinical summary
            st.divider()
            st.subheader("📋 Clinical Summary")

            s1, s2 = st.columns(2)
            with s1:
                st.markdown("**Heart Rate Analysis:**")
                if hr == 0:
                    st.write("⚪ Could not determine heart rate")
                elif hr < 60:
                    st.write(f"🟡 Bradycardia — slow heart rate ({hr} BPM)")
                elif hr <= 100:
                    st.write(f"🟢 Normal heart rate ({hr} BPM)")
                elif hr <= 150:
                    st.write(f"🟡 Tachycardia — fast heart rate ({hr} BPM)")
                else:
                    st.write(f"🔴 Severe tachycardia ({hr} BPM)")

            with s2:
                st.markdown("**Rhythm Regularity:**")
                if rrv < 3:
                    st.write("🟢 Very regular rhythm")
                elif rrv < 8:
                    st.write("🟡 Slightly irregular rhythm")
                else:
                    st.write("🔴 Irregular rhythm detected")

    # ── Condition Reference ───────────────────────────────
    st.divider()
    with st.expander("📖 Condition Reference Guide"):
        ref_data = {
            "Condition": ["Normal Sinus Rhythm","SVT / Supraventricular","Ventricular (PVC)","Fusion Beat","Unclassifiable"],
            "What it means": [
                "Heart beats normally and regularly",
                "Fast rhythm starting in upper chambers",
                "Extra beat from lower chambers",
                "Normal + abnormal beat combined",
                "Pattern unclear, needs manual review"
            ],
            "Action needed": [
                "No action needed",
                "Consult cardiologist",
                "Seek medical attention",
                "Doctor review recommended",
                "Manual ECG review"
            ]
        }
        st.table(pd.DataFrame(ref_data))

st.divider()
st.caption("⚠️ For educational purposes only. Always consult a qualified medical professional for diagnosis.")