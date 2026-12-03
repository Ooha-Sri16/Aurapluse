import os
import requests
import pandas as pd
import joblib
from datetime import datetime, timezone, timedelta
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ["SUPABASE_URL"]
SUPABASE_KEY = os.environ["SUPABASE_KEY"]
supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
model = joblib.load("models/aqi_model.joblib")

CITIES = {
    "Hyderabad": (17.3850, 78.4867),
    "Delhi": (28.6139, 77.2090),
    "Bengaluru": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Chennai": (13.0827, 80.2707),
}

def get_risk_category(aqi: float) -> str:
    if aqi <= 50:
        return "Good"
    elif aqi <= 100:
        return "Moderate"
    elif aqi <= 150:
        return "Unhealthy for Sensitive Groups"
    elif aqi <= 200:
        return "Unhealthy"
    else:
        return "Very Unhealthy / Severe"

def run_pipeline():
    now_utc = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    for city, (lat, lon) in CITIES.items():
        aq_url = (
            f"https://air-quality-api.open-meteo.com/v1/air-quality"
            f"?latitude={lat}&longitude={lon}"
            f"&hourly=pm10,pm2_5,nitrogen_dioxide,us_aqi&past_days=1&forecast_days=1"
        )
        wx_url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={lat}&longitude={lon}"
            f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m&past_days=1&forecast_days=1"
        )

        aq = requests.get(aq_url, timeout=30).json()["hourly"]
        wx = requests.get(wx_url, timeout=30).json()["hourly"]

        df = pd.DataFrame({
            "time": pd.to_datetime(aq["time"], utc=True),
            "pm2_5": aq["pm2_5"],
            "pm10": aq["pm10"],
            "no2": aq["nitrogen_dioxide"],
            "us_aqi": aq["us_aqi"],
            "temperature": wx["temperature_2m"],
            "humidity": wx["relative_humidity_2m"],
            "wind_speed": wx["wind_speed_10m"],
        }).dropna()

        # Filter up to the current UTC hour so we use observed/current data rather than future forecast rows
        df = df[df["time"] <= now_utc].sort_values("time")
        latest = df.iloc[-1]

        record = {
            "city": city,
            "recorded_at": latest["time"].isoformat(),
            "pm2_5": float(latest["pm2_5"]),
            "pm10": float(latest["pm10"]),
            "no2": float(latest["no2"]),
            "temperature": float(latest["temperature"]),
            "humidity": float(latest["humidity"]),
            "wind_speed": float(latest["wind_speed"]),
            "us_aqi": float(latest["us_aqi"]),
        }
        supabase.table("live_readings").upsert(record, on_conflict="city,recorded_at").execute()

        X_live = pd.DataFrame([{
            "pm2_5": latest["pm2_5"],
            "pm10": latest["pm10"],
            "no2": latest["no2"],
            "temperature": latest["temperature"],
            "humidity": latest["humidity"],
            "wind_speed": latest["wind_speed"],
            "aqi_lag_1h": df.iloc[-2]["us_aqi"],
            "aqi_lag_3h": df.iloc[-4]["us_aqi"],
            "pm25_roll_6h": df["pm2_5"].tail(6).mean(),
            "hour": latest["time"].hour,
        }])

        pred_aqi = float(model.predict(X_live)[0])
        pred_record = {
            "city": city,
            "predicted_at": datetime.now(timezone.utc).isoformat(),
            "target_hour": (latest["time"] + timedelta(hours=1)).isoformat(),
            "predicted_aqi": round(pred_aqi, 1),
            "risk_category": get_risk_category(pred_aqi),
        }
        supabase.table("predictions").insert(pred_record).execute()
        print(f"[{city}] Observed AQI: {latest['us_aqi']} -> Predicted (+1h): {pred_aqi:.1f} ({pred_record['risk_category']})")

if __name__ == "__main__":
    run_pipeline()