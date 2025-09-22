# random_forest_regressor_app.py

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------------------
# Streamlit App Layout
# ---------------------------
st.title("Random Forest Regressor for Crowdfunding Prediction")

# Upload CSV file
uploaded_file = st.file_uploader("Upload your dataset (CSV)", type="csv")

if uploaded_file is not None:
    # Load dataset
    df = pd.read_csv(uploaded_file)
    st.write("### Dataset Preview", df.head())

    # Ask user for target column
    target_col = st.selectbox("Select Target Column (numeric)", df.columns)

    # Features and target
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # ---------------------------
    # Encode categorical columns
    # ---------------------------
    X = pd.get_dummies(X, drop_first=True)

    # ---------------------------
    # Train-test split
    # ---------------------------
    test_size = 0.15
    if len(df) < 10:
        test_size = 0.2  # small datasets

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # ---------------------------
    # Train Random Forest Regressor
    # ---------------------------
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # ---------------------------
    # Metrics Calculation
    # ---------------------------
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.subheader("Performance Metrics")
    metrics_df = pd.DataFrame({
        "RMSE": [rmse],
        "MSE": [mse],
        "MAE": [mae],
        "R² Score": [r2]
    })
    st.dataframe(metrics_df.style.format("{:.4f}"))

    # ---------------------------
    # Feature Importance
    # ---------------------------
    st.subheader("Feature Importance")
    importance = model.feature_importances_
    feature_names = X.columns
    feat_df = pd.DataFrame({"Feature": feature_names, "Importance": importance})
    feat_df = feat_df.sort_values(by="Importance", ascending=False)

    fig_imp, ax_imp = plt.subplots(figsize=(8, 6))
    sns.barplot(data=feat_df.head(15), x="Importance", y="Feature", ax=ax_imp, palette="viridis")
    ax_imp.set_title("Top 15 Features")
    st.pyplot(fig_imp)

else:
    st.info("👆 Upload a CSV file to begin.")
