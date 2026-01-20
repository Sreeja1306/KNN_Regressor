import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------- Page Config ----------------
st.set_page_config(page_title="KNN Regression", layout="wide")
st.title("End-to-End KNN Regression Application")

# ---------------- Instructions ----------------
st.markdown("""
### Dataset Requirements
- Upload a CSV file
- Target column must be numeric (continuous)
- Feature columns must be numeric
""")

# ---------------- Step 1: Upload Dataset ----------------
uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])

if uploaded_file is None:
    st.warning("Please upload a CSV file to proceed")
    st.stop()

df = pd.read_csv(uploaded_file)
st.success("Dataset loaded successfully")

# ---------------- Step 2: Preview ----------------
st.dataframe(df.head())
st.write("Shape:", df.shape)

# ---------------- Step 3: Select Target ----------------
numeric_cols = df.select_dtypes(include=np.number).columns

if len(numeric_cols) < 2:
    st.error("Dataset must contain at least two numeric columns")
    st.stop()

target_col = st.selectbox("Choose target (numeric)", numeric_cols)

# ---------------- Step 4: Data Validation ----------------
X = df.drop(columns=[target_col])
y = df[target_col]

non_numeric = X.select_dtypes(exclude=np.number).columns
if len(non_numeric) > 0:
    st.error(
        "This dataset cannot be used for regression because it contains "
        "categorical feature columns."
    )
    st.write("Categorical columns:", list(non_numeric))
    st.stop()

X = X.fillna(X.mean())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

st.success("Preprocessing completed")

# ---------------- Step 5: Model Configuration ----------------
k = st.slider("Number of Neighbors (k)", 1, 15, 5)
test_size = st.slider("Test Size", 0.2, 0.4, 0.25)

# ---------------- Step 6: Train-Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=test_size, random_state=42
)

# ---------------- Step 7: Model Training ----------------
model = KNeighborsRegressor(n_neighbors=k)
model.fit(X_train, y_train)

st.success("KNN regressor trained successfully")

# ---------------- Step 8: Evaluation ----------------
y_pred = model.predict(X_test)

st.metric("MSE", f"{mean_squared_error(y_test, y_pred):.2f}")
st.metric("MAE", f"{mean_absolute_error(y_test, y_pred):.2f}")
st.metric("R² Score", f"{r2_score(y_test, y_pred):.2f}")

# ---------------- Step 9: Actual vs Predicted ----------------
fig, ax = plt.subplots()
ax.scatter(y_test, y_pred)
ax.set_xlabel("Actual Values")
ax.set_ylabel("Predicted Values")
ax.set_title("Actual vs Predicted")

st.pyplot(fig)
