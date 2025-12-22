import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Prediction")
st.write("Predict student performance using Machine Learning")

# -------------------------------
# Load & preprocess data (cached)
# -------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("student_performance.csv")
    df = df.ffill()
    return df

df = load_data()

# Encode categorical columns
encoders = {}
for col in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# Split data
X = df.drop("Performance", axis=1)
y = df["Performance"]

# -------------------------------
# Train model (cached)
# -------------------------------
@st.cache_resource
def train_model(X, y):
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    model.fit(X, y)
    return model

model = train_model(X, y)

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.header("🧑‍🎓 Enter Student Details")

inputs = {}

for col in X.columns:
    inputs[col] = st.sidebar.slider(
        label=col,
        min_value=float(X[col].min()),
        max_value=float(X[col].max()),
        value=float(X[col].mean())
    )

input_df = pd.DataFrame([inputs])

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔮 Predict Performance"):
    prediction = model.predict(input_df)[0]
    st.success(f"📊 Predicted Performance Score: **{prediction:.2f}**")
