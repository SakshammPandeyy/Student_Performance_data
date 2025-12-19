import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# --------------------------------
# Load Dataset
# --------------------------------
df = pd.read_csv("Student_performance_data (1).csv")

# Handle missing values
df.fillna(method="ffill", inplace=True)

# Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])

# Split features and target
X = df.drop("Performance", axis=1)
y = df["Performance"]

# Train model
model = RandomForestRegressor(
    n_estimators=200,
    random_state=42
)
model.fit(X, y)

# --------------------------------
# Streamlit UI
# --------------------------------
st.title("🎓 Student Performance Prediction")
st.write("Predict student performance using Machine Learning")

st.sidebar.header("Enter Student Details")

inputs = {}

for col in X.columns:
    if df[col].dtype in ["int64", "float64"]:
        inputs[col] = st.sidebar.slider(
            col,
            float(df[col].min()),
            float(df[col].max()),
            float(df[col].mean())
        )
    else:
        inputs[col] = st.sidebar.selectbox(
            col,
            df[col].unique()
        )

input_df = pd.DataFrame([inputs])

# Prediction
if st.button("Predict Performance"):
    prediction = model.predict(input_df)[0]
    st.success(f"📊 Predicted Performance Score: {prediction:.2f}")
