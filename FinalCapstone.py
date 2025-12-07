#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 16:06:36 2025

@author: vincentfanning
"""

# =====================================
# Air Quality Modeling and EDA Pipeline
# =====================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor

sns.set(style="whitegrid")


# =====================================
# Safe Feature Creation Helper
# =====================================
def safe_create_feature(df, col_name, formula):
    """Creates a feature only if all required columns exist."""
    try:
        df[col_name] = formula()
    except KeyError:
        print(f"⚠️ Skipped feature '{col_name}' (missing required column)")


# =====================================
# Exploratory Data Analysis
# =====================================
def eda_air_quality(file_path, city_name):
    print(f"\n================== {city_name} Dataset Analysis =================")

    # Load
    try:
        df = pd.read_csv(file_path)
        print("\n✅ File Loaded Successfully")
    except Exception as e:
        print(f"❌ Could not load file: {e}")
        return None

    # Convert date
    df["Date Local"] = pd.to_datetime(df["Date Local"], errors="coerce")

    # Missing values
    print("\n--- Missing Values ---")
    print(df.isna().sum())

    # -------- Feature Engineering (SAFE) --------
    safe_create_feature(df, "High_PM25_Day",
                        lambda: np.where(df["Arithmetic Mean(PM)"] > 35, 1, 0))

    safe_create_feature(df, "Combined_AQI",
                        lambda: df[["PM AQI", "Ozone AQI"]].mean(axis=1))

    if city_name == "Los Angeles":
        safe_create_feature(df, "Temp_Humidity_Index",
                            lambda: df["air_temp(F)"] * (df["relative_humidity(%)"] / 100))

        safe_create_feature(df, "Wind_Vis_Ratio",
                            lambda: df["wind_speed(mi/hr)"] / (df["visibility(Stat_mi)"] + 1e-3))

    elif city_name == "New York City":
        safe_create_feature(df, "Temp_Precip_Interaction",
                            lambda: df["Average Temperature"] * (df["Precipitation"] + 1e-3))

        safe_create_feature(df, "Fog_Binary",
                            lambda: df["Fog"].fillna(0))

    # -------- Correlation Heatmap --------
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    plt.figure(figsize=(12, 10))
    sns.heatmap(df[numeric_cols].corr(), annot=False, cmap="coolwarm")
    plt.title(f"{city_name} - Correlation Heatmap")
    plt.show()

    # -------- PCA Visualization --------
    df_pca = df[numeric_cols].fillna(df[numeric_cols].median())
    if df_pca.shape[1] > 3:
        scaled = StandardScaler().fit_transform(df_pca)
        pca = PCA(n_components=2)
        pcs = pca.fit_transform(scaled)

        plt.figure(figsize=(7, 6))
        plt.scatter(pcs[:, 0], pcs[:, 1], alpha=0.4)
        plt.title(f"{city_name} - PCA (2 Components)")
        plt.xlabel("PC1")
        plt.ylabel("PC2")
        plt.show()

        print(f"PCA Explained Variance: {pca.explained_variance_ratio_.sum():.2%}")

    return df


# =====================================
# Prepare Data for Modeling (AQI Target)
# =====================================
def prepare_data(df):
    df_model = df.copy()

    # Use AQI as target to avoid PM2.5 leakage
    target_candidates = ["PM AQI", "AQI", "Combined_AQI"]
    y_col = None

    for col in target_candidates:
        if col in df_model.columns:
            y_col = col
            break

    if y_col is None:
        raise ValueError("No AQI-like target column found.")

    print(f"\n📌 Using target variable: {y_col}")

    # Drop rows missing the target
    df_model = df_model.dropna(subset=[y_col])

    # Build feature set
    ignore_cols = ["Arithmetic Mean(PM)", "PM AQI", "Ozone AQI", y_col]
    X = df_model.select_dtypes(include=[np.number]).drop(columns=[c for c in ignore_cols if c in df_model.columns])
    y = df_model[y_col]

    # Fill missing
    X = X.fillna(X.median())

    return train_test_split(X, y, test_size=0.2, random_state=42), X.columns


# =====================================
# Regression + Overfitting Control
# =====================================
def regression_models(df, city_name):
    (X_train, X_test, y_train, y_test), feature_names = prepare_data(df)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42)
    }

    print(f"\n================== {city_name} Model Results =================")

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)

        r2 = r2_score(y_test, preds)
        rmse = np.sqrt(mean_squared_error(y_test, preds))

        print(f"\n--- {name} ---")
        print(f"R²: {r2:.3f}  |  RMSE: {rmse:.3f}")

        # Prediction scatterplot
        plt.figure(figsize=(6, 5))
        plt.scatter(y_test, preds, alpha=0.5)
        plt.title(f"{city_name} - {name}: Actual vs Predicted")
        plt.xlabel("Actual AQI")
        plt.ylabel("Predicted AQI")
        plt.show()

        # Feature importance (RF only)
        if name == "Random Forest Regressor":
            importances = pd.Series(model.feature_importances_, index=feature_names)
            top = importances.sort_values(ascending=False).head(10)

            plt.figure(figsize=(8, 6))
            top.plot(kind="bar")
            plt.title(f"{city_name} - Top Feature Importances")
            plt.ylabel("Importance Score")
            plt.show()

    # ----- Hyperparameter Tuning -----
    print(f"\n================== {city_name} Overfitting Reduction =================")

    rf = RandomForestRegressor(random_state=42)
    param_grid = {
        "n_estimators": [50, 100],
        "max_depth": [5, 10, 20],
        "min_samples_split": [2, 10]
    }

    grid = GridSearchCV(rf, param_grid, cv=10, scoring="r2", n_jobs=-1)
    grid.fit(X_train_scaled, y_train)

    print("Best RF Params:", grid.best_params_)
    print("Best CV Score:", grid.best_score_)

    ridge_scores = cross_val_score(Ridge(1.0), X_train_scaled, y_train, cv=10, scoring="r2")
    print(f"Ridge Mean CV Score: {ridge_scores.mean():.3f}")


# =====================================
# RUN EVERYTHING
# =====================================
la_df = eda_air_quality("LAFinal_Cleaned.csv", "Los Angeles")
ny_df = eda_air_quality("NYFinal_Cleaned.csv", "New York City")

regression_models(la_df, "Los Angeles")
regression_models(ny_df, "New York City")

