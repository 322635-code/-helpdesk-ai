
from pathlib import Path
from io import StringIO

import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


# PAGE SETTINGS
st.set_page_config(
    page_title="HelpDesk AI",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 HelpDesk AI")

st.write(
    "HelpDesk AI uses machine learning to organize support "
    "requests into Technology, Billing, or Account Access."
)

st.divider()


# LOAD DATASET
DATA_FILE = Path(__file__).parent / "tickets.csv"

if not DATA_FILE.exists():
    st.error(
        "tickets.csv was not found. Please put it in the "
        "same folder as app.py."
    )
    st.stop()


try:
    csv_contents = DATA_FILE.read_text(encoding="utf-8")
    data = pd.read_csv(StringIO(csv_contents))

except Exception:
    st.error("Unable to read tickets.csv. Please check your file.")
    st.stop()


# VALIDATE DATA
required_columns = {"request", "category"}

if not required_columns.issubset(data.columns):
    st.error("Your CSV must contain request and category columns.")
    st.stop()

if data[["request", "category"]].isnull().any().any():
    st.error("Your dataset contains missing values.")
    st.stop()

if (
    data["request"].astype(str).str.strip().eq("").any()
    or data["category"].astype(str).str.strip().eq("").any()
):
    st.error("Your dataset contains blank values.")
    st.stop()

expected_counts = {
    "Technology": 30,
    "Billing": 30,
    "Account Access": 30
}

actual_counts = data["category"].value_counts().to_dict()

if len(data) != 90 or actual_counts != expected_counts:
    st.error(
        "Invalid dataset! You need exactly 90 requests: "
        "30 Technology, 30 Billing, and 30 Account Access."
    )
    st.stop()


# TRAIN AND EVALUATE MODEL
@st.cache_data
def train_and_evaluate(csv_contents):

    df = pd.read_csv(StringIO(csv_contents))

    X = df["request"]
    y = df["category"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy, len(X_test)


model, accuracy, test_examples = train_and_evaluate(csv_contents)


# DATASET INFORMATION
st.subheader("📊 Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Total Requests", len(data))

with col2:
    st.metric("Test Examples", test_examples)

st.write("**Category Counts**")

counts = data["category"].value_counts().reindex(
    ["Technology", "Billing", "Account Access"],
    fill_value=0
)

st.write(counts)

st.metric(
    "Test Accuracy",
    f"{accuracy * 100:.1f}%"
)

st.caption(
    "Accuracy measures performance on fictional test data, "
    "not confidence in an individual prediction."
)

st.divider()


# CLASSIFY SUPPORT REQUESTS
st.subheader("🔍 Classify a Support Request")

request = st.text_area(
    "Enter your support request below:",
    height=150,
    placeholder="Example: My computer keeps freezing..."
)

if st.button(
    "Classify Request",
    type="primary",
    use_container_width=True
):

    if not request.strip():
        st.warning("Please enter a support request first.")

    else:
        prediction = model.predict([request.strip()])[0]

        st.success("Request classified!")

        if prediction == "Technology":
            st.info("💻 TECHNOLOGY")

        elif prediction == "Billing":
            st.info("💳 BILLING")

        elif prediction == "Account Access":
            st.info("🔐 ACCOUNT ACCESS")


st.divider()


# EXAMPLE REQUESTS
st.subheader("💡 Example Requests")

st.write("1. My computer keeps freezing.")
st.write("2. I was charged twice this month.")
st.write("3. I forgot my password.")


# HOW IT WORKS
st.subheader("⚙️ How It Works")

st.write("""
1. The app loads 90 fictional support requests.
2. The dataset is split into training and testing data.
3. TF-IDF converts words into numerical features.
4. Logistic Regression learns patterns from the training data.
5. The model predicts the category of a new request.
""")

st.divider()


# CLASSROOM DISCLAIMER
st.warning(
    "Classroom prototype trained on fictional examples. "
    "Predictions may be incorrect. Unrelated requests may still receive a category."
)
