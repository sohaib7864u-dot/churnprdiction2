import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Churn Predictor", page_icon="🏦", layout="wide")


@st.cache_resource
def load():
    return joblib.load("churn_model.joblib")


def add_features(d):
    """Same features as Step 7 of the notebook."""
    d = d.copy()
    d["Avg_Trans_Value"] = d["Total_Trans_Amt"] / d["Total_Trans_Ct"]
    d["Inactive_Ratio"] = d["Months_Inactive_12_mon"] / d["Months_on_book"]
    d["Contacts_per_Product"] = d["Contacts_Count_12_mon"] / d["Total_Relationship_Count"]
    # a zero divisor in an uploaded CSV gives infinity, which XGBoost rejects
    return d.replace([float("inf"), float("-inf")], float("nan"))


try:
    bundle = load()
except FileNotFoundError:
    st.error("churn_model.joblib not found. Keep it in the same folder as app.py.")
    st.stop()

# Used when the model file has no "info": (min, max, typical) from BankChurners.csv
DEFAULTS = {
    "Customer_Age": (26, 73, 46),
    "Gender": ["F", "M"],
    "Dependent_count": (0, 5, 2),
    "Education_Level": ["College", "Doctorate", "Graduate", "High School",
                        "Post-Graduate", "Uneducated", "Unknown"],
    "Marital_Status": ["Divorced", "Married", "Single", "Unknown"],
    "Income_Category": ["$120K +", "$40K - $60K", "$60K - $80K", "$80K - $120K",
                        "Less than $40K", "Unknown"],
    "Card_Category": ["Blue", "Gold", "Platinum", "Silver"],
    "Months_on_book": (13, 56, 36),
    "Total_Relationship_Count": (1, 6, 4),
    "Months_Inactive_12_mon": (0, 6, 2),
    "Contacts_Count_12_mon": (0, 6, 2),
    "Credit_Limit": (1438.3, 34516.0, 4549.0),
    "Total_Revolving_Bal": (0, 2517, 1276),
    "Avg_Open_To_Buy": (3.0, 34516.0, 3474.0),
    "Total_Amt_Chng_Q4_Q1": (0.0, 3.397, 0.736),
    "Total_Trans_Amt": (510, 18484, 3899),
    "Total_Trans_Ct": (10, 139, 67),
    "Total_Ct_Chng_Q4_Q1": (0.0, 3.714, 0.702),
    "Avg_Utilization_Ratio": (0.0, 0.999, 0.176),
}

# Works with both file formats: {"model", "info"} and {"pipeline", "feature_columns"}
model = bundle.get("model", bundle.get("pipeline"))
info = bundle.get("info", DEFAULTS)

st.title("🏦 Bank Customer Churn Predictor")
threshold = st.sidebar.slider("Risk threshold", 0.10, 0.90, 0.50, 0.05,
                              help="Scores at or above this are flagged as likely to leave.")
single, batch = st.tabs(["Single customer", "Upload CSV"])

with single:
    with st.form("customer"):
        values, cols = {}, st.columns(3)
        for i, (name, spec) in enumerate(info.items()):
            label = name.replace("_", " ")
            with cols[i % 3]:
                if isinstance(spec, list):
                    values[name] = st.selectbox(label, spec)
                else:
                    low, high, mid = spec
                    kind = int if isinstance(low, int) else float
                    values[name] = st.number_input(label, kind(low), kind(high), kind(mid))
        submitted = st.form_submit_button("Predict", type="primary")

    if submitted:
        score = float(model.predict_proba(add_features(pd.DataFrame([values])))[0, 1])
        st.metric("Churn risk score", f"{score:.0%}")
        st.progress(score)
        if score >= threshold:
            st.error("Likely to leave: consider a retention offer.")
        else:
            st.success("Likely to stay.")

with batch:
    file = st.file_uploader("CSV with the same columns as BankChurners.csv", type="csv")
    if file:
        data = pd.read_csv(file)
        missing = [c for c in info if c not in data.columns]
        if missing:
            st.error("Missing columns: " + ", ".join(missing))
        else:
            scores = model.predict_proba(add_features(data[list(info)]))[:, 1]
            out = data.drop(columns=[c for c in data if c.startswith("Naive_Bayes")])
            out["Risk_Score"] = scores.round(3)
            out["Prediction"] = ["Leave" if s >= threshold else "Stay" for s in scores]
            out = out.sort_values("Risk_Score", ascending=False)
            st.metric("Customers at risk", int((scores >= threshold).sum()))
            st.dataframe(out, hide_index=True)
            st.download_button("Download results", out.to_csv(index=False),
                               "churn_predictions.csv", "text/csv")
