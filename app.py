from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

THRESHOLD = 0.60

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")


st.markdown("""
<style>
.stApp { background-color: #F5EBD7; color: #002366; }
header[data-testid="stHeader"] { background-color: #F5EBD7; }
h1, h2, h3 { color: #002366 !important; }
h1 { border-bottom: 5px solid #B7501F; }
.stApp p, .stApp label { color: #002366; }
button[data-baseweb="tab"][aria-selected="true"] p { color: #B7501F; }
div[data-testid="stMetricValue"] { color: #046A4E; }
div[data-testid="stProgress"] div[role="progressbar"] > div > div > div { background-color: #046A4E; }
div[data-testid="stVerticalBlockBorderWrapper"], div[data-testid="stMetric"] { background-color: #FBF6EA; }
div[data-testid="stMetric"] * { color: #046A4E !important; }
div[data-testid="stCaptionContainer"] * { color: #002366 !important; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def train():
    here = Path(__file__).parent
    folders = [here, Path.home() / "churn-project", Path.home() / "Downloads"]
    path = next(f for d in folders for f in d.glob("*Churn*.csv*"))
    df = pd.read_csv(path).drop(columns="customerID")
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    y = df.pop("Churn").map({"Yes": 1, "No": 0})
    X = pd.get_dummies(df, drop_first=True, dtype=int)
    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced"))
    model.fit(X_train, y_train)
    return X.columns, model


columns, model = train()


def risk(customer):
    x = pd.get_dummies(pd.DataFrame([customer]))
    x = x.reindex(columns=columns, fill_value=0).astype(float)
    return model.predict_proba(x)[0, 1]


def yes_no(label):
    return st.radio(label, ["No", "Yes"], horizontal=True)


st.title("📉 Will this customer leave?")
st.write("Enter a telecom customer's details to see how likely they are to "
         "cancel, compared with other customers.")

left, right = st.columns([3, 2], gap="large")

with left:
    account, services, personal = st.tabs(["💳 Account", "📡 Services", "👤 Personal"])

    with account:
        tenure = st.slider("Months as a customer", 0, 72, 12)
        monthly = st.slider("Monthly bill ($)", 18.0, 120.0, 70.0, step=0.5)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        payment = st.selectbox("Payment method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        paperless = yes_no("Paperless billing")

    with services:
        phone = yes_no("Phone service")
        lines = yes_no("Multiple phone lines") if phone == "Yes" else "No phone service"
        internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        addons = {
            "OnlineSecurity": "Online security",
            "OnlineBackup": "Online backup",
            "DeviceProtection": "Device protection",
            "TechSupport": "Tech support",
            "StreamingTV": "Streaming TV",
            "StreamingMovies": "Streaming movies",
        }
        chosen = {}
        for key, label in addons.items():
            chosen[key] = yes_no(label) if internet != "No" else "No internet service"

    with personal:
        gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
        senior = yes_no("Senior citizen")
        partner = yes_no("Has a partner")
        dependents = yes_no("Has dependents")

customer = {
    "gender": gender,
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": lines,
    "InternetService": internet,
    **chosen,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": tenure * monthly,  # estimate
}

score = risk(customer)

with right:
    with st.container(border=True):
        st.subheader("Result")
        st.metric("Churn risk score", f"{score * 100:.0f} / 100")
        st.progress(float(score))
        if score >= THRESHOLD:
            colour, message = "#B7501F", "High risk: consider a retention offer"
        elif score >= 0.35:
            colour, message = "#002366", "Medium risk: keep an eye on this customer"
        else:
            colour, message = "#046A4E", "Low risk: likely to stay"
        st.markdown(
            f'<div style="background:{colour};padding:14px 18px;border-radius:10px;">'
            f'<span style="color:#FFFFFF;font-weight:600;">{message}</span></div>',
            unsafe_allow_html=True)
        st.caption("This is a ranking score, not an exact probability.")

    with st.container(border=True):
        st.subheader("What if we changed something?")
        ideas = {}
        if contract != "Two year":
            ideas["Move to a two-year contract"] = {"Contract": "Two year"}
        if chosen["TechSupport"] == "No":
            ideas["Add tech support"] = {"TechSupport": "Yes"}
        if payment == "Electronic check":
            ideas["Switch to automatic card payment"] = {
                "PaymentMethod": "Credit card (automatic)"}

        if not ideas:
            st.write("No suggested changes for this customer.")
        for name, change in ideas.items():
            new_score = risk({**customer, **change})
            st.write(f"**{name}:** {score * 100:.0f} → {new_score * 100:.0f}")
        st.caption("Model estimates based on past patterns, not guaranteed effects. "
                   "The monthly bill is held unchanged.")
