import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from pathlib import Path


# -----------------------------
# App configuration
# -----------------------------
st.set_page_config(page_title="CardioGuard AI", page_icon="❤️", layout="wide")
MODEL_PATH = Path(__file__).parent / "cardioguard_model.pkl"


# -----------------------------
# Load the trained pipeline once per app session cache
# -----------------------------
@st.cache_resource
def load_model():
    # Load only a model file you created yourself or otherwise trust.
    return joblib.load(MODEL_PATH)
@st.cache_resource
def load_model():
    return joblib.load("cardioguard_model.pkl")

model = load_model()


# -----------------------------
# Page styling
# -----------------------------
st.markdown(
    """
    <style>
      .main-title {font-size:2.25rem;font-weight:750;color:#0f3557;}
      .sub-title {color:#526579;font-size:1.05rem;}
      .disclaimer {padding:0.9rem 1rem;border-radius:0.6rem;background:#fff4df;
                  border:1px solid #f0d19a;color:#6a4a13;}
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------
# Header
# -----------------------------
st.markdown('<div class="main-title">❤️ CardioGuard AI</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-title">Educational heart-disease classification prototype using a machine-learning model.</div>',
    unsafe_allow_html=True,
)
st.write("")
st.markdown(
    '<div class="disclaimer"><b>Research prototype—not a medical device.</b> '
    'This model is trained on a small historical dataset and is not validated for clinical use. '
    'Its output is a dataset-model probability, not an individual’s real-world future heart attack risk, '
    'diagnosis, or medical advice. Do not use it to make treatment or emergency decisions.</div>',
    unsafe_allow_html=True,
)

# -----------------------------
# Sidebar project details
# -----------------------------
st.sidebar.header("About this prototype")
st.sidebar.write("**Model:** trained scikit-learn pipeline with XGBoost")
st.sidebar.write("**Dataset:** UCI Heart Disease (binary target: original target > 0)")
st.sidebar.write("**Inference:** local prediction in this Streamlit app")
st.sidebar.write("**Inputs:** dataset-coded clinical fields")
st.sidebar.caption("Only load model artifacts from trusted sources. Pickle/joblib files can execute code when loaded.")


# -----------------------------
# Collect input features
# -----------------------------
st.header("Patient feature inputs")
st.caption("Enter values as represented by the original dataset. Category codes are not clinical interpretations.")

with st.form("patient_input_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age (years)", min_value=1, max_value=120, value=55, step=1)
        sex = st.selectbox("Sex code", options=[0, 1], index=1, help="Dataset code: 0 or 1; refer to dataset documentation.")
        cp = st.selectbox("Chest pain type (cp)", options=[1, 2, 3, 4], index=0)
        trestbps = st.number_input("Resting blood pressure (trestbps)", min_value=50, max_value=300, value=130, step=1, help="mm Hg; use the dataset's expected units.")

    with col2:
        chol = st.number_input("Serum cholesterol (chol)", min_value=0, max_value=1000, value=240, step=1, help="mg/dL in this dataset; confirm values and missing-code conventions.")
        fbs = st.selectbox("Fasting blood sugar code (fbs)", options=[0, 1], index=0)
        restecg = st.selectbox("Resting ECG code (restecg)", options=[0, 1, 2], index=0)
        thalach = st.number_input("Maximum heart rate achieved (thalach)", min_value=20, max_value=250, value=150, step=1)

    with col3:
        exang = st.selectbox("Exercise-induced angina code (exang)", options=[0, 1], index=0)
        oldpeak = st.number_input("Oldpeak", min_value=-5.0, max_value=10.0, value=1.0, step=0.1, help="Dataset measurement; not a stand-alone clinical interpretation.")
        slope = st.selectbox("Slope code (slope)", options=[1, 2, 3], index=1)
        ca = st.selectbox("Major-vessel count code (ca)", options=[0, 1, 2, 3], index=0)
        thal = st.selectbox("Thal code (thal)", options=[3, 6, 7], index=0)

    submitted = st.form_submit_button("Estimate model probability", type="primary", use_container_width=True)


# -----------------------------
# Make prediction and display
# -----------------------------
if submitted:
    # Keep input names and ordering consistent with the training dataset.
    patient = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }])

    try:
        pipeline = load_model()
        predicted_probability = float(pipeline.predict_proba(patient)[0, 1])
        predicted_class = int(pipeline.predict(patient)[0])

        st.divider()
        st.header("Model output")
        st.caption("Probability shown is for the model's dataset-defined positive class—not a validated clinical risk estimate.")


        left, right = st.columns([1, 1])
        with left:
            st.metric("Estimated positive-class probability", f"{predicted_probability:.1%}")
            st.write("Model class output:", "Positive class (1)" if predicted_class == 1 else "Negative class (0)")
            st.write("This label reflects the model's default classification threshold and dataset mapping only.")

        with right:
            gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=predicted_probability * 100,
                number={"suffix": "%", "font": {"size": 34}},
                title={"text": "Positive-class model probability"},
                gauge={
                    "axis": {"range": [0, 100], "ticksuffix": "%"},
                    "bar": {"color": "#147D92"},
                    "steps": [
                        {"range": [0, 100], "color": "#E9EEF3"},
                    ],
                },
            ))
            gauge.update_layout(height=280, margin=dict(l=20, r=20, t=45, b=15))
            st.plotly_chart(gauge, use_container_width=True)

        st.subheader("Entered values")
        st.dataframe(patient, use_container_width=True, hide_index=True)


        st.info(
            "A low model probability does not rule out heart disease, and a high model probability does not confirm it. "
            "If you have symptoms or concerns, consult a qualified healthcare professional. For severe or sudden symptoms "
            "such as chest pain, trouble breathing, fainting, or similar emergency signs, seek emergency care immediately."
        )

    except FileNotFoundError:
        st.error("Model file not found. Place cardioguard_model.pkl beside app.py before running the app.")
    except Exception as error:
        st.error(f"Prediction could not be completed. Check that the model was trained with these feature names and types. Details: {error}")


# -----------------------------
# Footer
# -----------------------------
st.divider()
st.caption("CardioGuard AI • Capstone educational prototype • No clinical validation")
