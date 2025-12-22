import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder

# ---------------------------------------------------
# Page Configuration
# ---------------------------------------------------
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

st.title("🎓 Student Performance Predictor")

st.markdown("""
This application helps **predict a student's academic performance**
based on factors like study habits, attendance, and other inputs.

💡 **Why this matters in real life:**
- Colleges can identify **at-risk students early**
- Teachers can plan **extra support**
- Students can understand how habits affect performance
""")

# ---------------------------------------------------
# Load Dataset
# ---------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("student_performance.csv")
    df = df.ffill()  # handle missing values safely
    return df

df = load_data()

st.subheader("📊 Dataset Preview")
st.dataframe(df.head())

# ---------------------------------------------------
# Encode Categorical Columns
# ---------------------------------------------------
st.subheader("⚙️ Data Preparation")

st.markdown("""
Machine Learning models understand **numbers**, not text.
So we convert categorical values (like *Yes/No*, *Male/Female*) into numbers.
""")

encoders = {}
for col in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le

# ---------------------------------------------------
# Define Features & Target (Auto-detected)
# ---------------------------------------------------
target_col = df.columns[-1]   # assume last column is performance

X = df.drop(columns=[target_col])
y = df[target_col]

st.markdown(f"""
🎯 **Target Variable:** `{target_col}`  
📥 **Input Features:** {len(X.columns)} student-related factors
""")

# ---------------------------------------------------
# Train Machine Learning Model
# ---------------------------------------------------
@st.cache_resource
def train_model(X, y):
    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )
    model.fit(X, y)
    return model

model = train_model(X, y)

st.success("✅ Machine Learning model trained successfully!")

# ---------------------------------------------------
# User Input Section
# ---------------------------------------------------
st.subheader("🧑‍🎓 Enter Student Details")

st.markdown("""
Adjust the values below to represent a student.
The model will predict the **expected performance score**.
""")

input_data = {}

for col in X.columns:
    input_data[col] = st.slider(
        label=col,
        min_value=float(X[col].min()),
        max_value=float(X[col].max()),
        value=float(X[col].mean())
    )

input_df = pd.DataFrame([input_data])

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------
if st.button("🔮 Predict Performance"):
    prediction = model.predict(input_df)[0]

    st.subheader("📈 Prediction Result")
    st.success(f"Predicted Performance Score: **{prediction:.2f}**")

    st.markdown("""
    🧠 **How to interpret this:**
    - Higher score → Better academic performance
    - Lower score → Student may need academic support

    ⚠️ This prediction is based on historical data patterns,
    not a final judgment.
    """)
