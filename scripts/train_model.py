import os
import requests
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

CITIES = {
    "Hyderabad": (17.3850, 78.4867),
    "Delhi": (28.6139, 77.2090),
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Chennai": (13.0827, 80.2707),
}

def fetch_training_data():
    all_dfs = []
    for city, (lat, lon) in CITIES.items():
        aq_url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality"
            f"?latitude={lat}&longitude={lon}"
            f"&hourly=pm10,pm2_5,nitrogen_dioxide,us_aqi&past_days=90&forecast_days=1"
        )
        wx_url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m&past_days=90&forecast_days=1"
        )

        aq = requests.get(aq_url, timeout=30).json()["hourly"]
        wx = requests.get(wx_url, timeout=30).json()["hourly"]

        df = pd.DataFrame({
            "time": pd.to_datetime(aq["time"]),
            "city": city,
            "pm2_5": aq["pm2_5"],
            "pm10": aq["pm10"],
            "no2": aq["nitrogen_dioxide"],
            "us_aqi": aq["us_aqi"],
            "temperature": wx["temperature_2m"],
            "humidity": wx["relative_humidity_2m"],
            "wind_speed": wx["wind_speed_10m"],
        }).dropna()

        df = df.sort_values("time")
        df["aqi_lag_1h"] = df["us_aqi"].shift(1)
        df["aqi_lag_3h"] = df["us_aqi"].shift(3)
        df["pm25_roll_6h"] = df["pm2_5"].rolling(6).mean()
        df["hour"] = df["time"].dt.hour
        df["target_next_aqi"] = df["us_aqi"].shift(-1)
        all_dfs.append(df.dropna())

    return pd.concat(all_dfs, ignore_index=True)

if __name__ == "__main__":
    print("Fetching 90 days of hourly air quality & weather telemetry...")
    data = fetch_training_data()
    print(f"Total clean training records collected: {len(data)}")

    features = [
        "pm2_5", "pm10", "no2", "temperature", "humidity",
        "wind_speed", "aqi_lag_1h", "aqi_lag_3h", "pm25_roll_6h", "hour"
    ]
    X = data[features]
    y = data["target_next_aqi"]

    split = int(len(data) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    lr = LinearRegression().fit(X_train, y_train)
    lr_preds = lr.predict(X_test)
    print(
        f"Linear Regression -> R2: {r2_score(y_test, lr_preds):.3f} | "
        f"MAE: {mean_absolute_error(y_test, lr_preds):.2f} | "
        f"RMSE: {root_mean_squared_error(y_test, lr_preds):.2f}"
    )

    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1).fit(X_train, y_train)
    rf_preds = rf.predict(X_test)
    print(
        f"Random Forest     -> R2: {r2_score(y_test, rf_preds):.3f} | "
        f"MAE: {mean_absolute_error(y_test, rf_preds):.2f} | "
        f"RMSE: {root_mean_squared_error(y_test, rf_preds):.2f}"
    )

    os.makedirs("models", exist_ok=True)
    joblib.dump(rf, "models/aqi_model.joblib")
    print("Model saved to models/aqi_model.joblib")