import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="Car Price Predictor", layout="wide")

# Load data
@st.cache_data
def load_data():
    return pd.read_csv("CarPrice_Assignment.csv")

data = load_data()

st.title("🚗 Car Price Predictor")
st.caption("Multiple Linear Regression on the CarPrice dataset (based on Lab 1)")

# Train model (cached so it only runs once)
FEATURES = [
    "enginesize", "horsepower", "curbweight", "citympg", "highwaympg",
    "fueltype", "aspiration", "carbody", "drivewheel", "enginetype",
]

@st.cache_resource
def train_model(df):
    X = df[FEATURES]
    y = df["price"]
    X = pd.get_dummies(X, drop_first=True)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "MSE": mean_squared_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred),
    }
    return model, X.columns, metrics, y_test, y_pred

model, model_columns, metrics, y_test, y_pred = train_model(data)

# Sidebar: New car inputs
st.sidebar.header("Enter Car Specifications")

enginesize = st.sidebar.slider("Engine Size", 60, 330, 120)
horsepower = st.sidebar.slider("Horsepower", 45, 290, 100)
curbweight = st.sidebar.slider("Curb Weight", 1480, 4070, 2500)
citympg = st.sidebar.slider("City MPG", 10, 50, 28)
highwaympg = st.sidebar.slider("Highway MPG", 15, 55, 34)
fueltype = st.sidebar.selectbox("Fuel Type", data["fueltype"].unique())
aspiration = st.sidebar.selectbox("Aspiration", data["aspiration"].unique())
carbody = st.sidebar.selectbox("Car Body", data["carbody"].unique())
drivewheel = st.sidebar.selectbox("Drive Wheel", data["drivewheel"].unique())
enginetype = st.sidebar.selectbox("Engine Type", data["enginetype"].unique())

predict_btn = st.sidebar.button("Predict Price", type="primary")

# Main layout: tabs
tab1, tab2, tab3 = st.tabs(["🔮 Prediction", "📊 Model Performance", "🔍 Explore Data"])

with tab1:
    st.subheader("Predict Price of a New Car")

    if predict_btn:
        new_car = pd.DataFrame({
            "enginesize": [enginesize],
            "horsepower": [horsepower],
            "curbweight": [curbweight],
            "citympg": [citympg],
            "highwaympg": [highwaympg],
            "fueltype": [fueltype],
            "aspiration": [aspiration],
            "carbody": [carbody],
            "drivewheel": [drivewheel],
            "enginetype": [enginetype],
        })
        new_car_encoded = pd.get_dummies(new_car, drop_first=True)
        new_car_encoded = new_car_encoded.reindex(columns=model_columns, fill_value=0)

        predicted_price = model.predict(new_car_encoded)[0]
        st.metric("Predicted Price", f"${predicted_price:,.2f}")
    else:
        st.info("Set the car's specs in the sidebar and click **Predict Price**.")

with tab2:
    st.subheader("Model Performance (on 20% held-out test set)")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("MAE", f"${metrics['MAE']:,.0f}")
    c2.metric("MSE", f"{metrics['MSE']:,.0f}")
    c3.metric("RMSE", f"${metrics['RMSE']:,.0f}")
    c4.metric("R² Score", f"{metrics['R2']:.2f}")

    st.markdown("**Actual vs Predicted Price**")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(y_test, y_pred, alpha=0.7)
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title("Actual vs Predicted Price")
    st.pyplot(fig)

    st.markdown("**Residual Plot**")
    residuals = y_test - y_pred
    fig2, ax2 = plt.subplots(figsize=(6, 4))
    ax2.scatter(y_pred, residuals, alpha=0.7)
    ax2.axhline(y=0, linestyle="--", color="red")
    ax2.set_xlabel("Predicted Price")
    ax2.set_ylabel("Residuals")
    ax2.set_title("Regression Prediction Errors")
    st.pyplot(fig2)

with tab3:
    st.subheader("Dataset Overview")
    st.dataframe(data.head(10))
    st.write(f"Rows: {data.shape[0]}, Columns: {data.shape[1]}")

    st.markdown("**Price Distribution**")
    fig3, ax3 = plt.subplots(figsize=(6, 4))
    ax3.hist(data["price"], bins=20)
    ax3.set_xlabel("Price")
    ax3.set_ylabel("Number of Cars")
    st.pyplot(fig3)

    st.markdown("**Correlation Heatmap**")
    fig4, ax4 = plt.subplots(figsize=(10, 8))
    sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm", ax=ax4, fmt=".2f")
    st.pyplot(fig4)