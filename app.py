import os
import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

st.set_page_config(page_title="AuraPulse AQI Forecaster", layout="wide")
st.title("AuraPulse: Real-Time Air Quality & Health Risk Forecasting")
st.caption("Live environmental telemetry & ML forecasting pipeline powered by Open-Meteo, Supabase & Scikit-learn")

# Supports both local .env and Streamlit Community Cloud secrets
supabase_url = os.getenv("SUPABASE_URL") or st.secrets["SUPABASE_URL"]
supabase_key = os.getenv("SUPABASE_KEY") or st.secrets["SUPABASE_KEY"]
supabase = create_client(supabase_url, supabase_key)

city = st.sidebar.selectbox("Select Indian Metro City", ["Hyderabad", "Delhi", "Bengaluru", "Mumbai", "Chennai"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Model Specs:** Random Forest Regressor trained on 90-day hourly pollutant & meteorological lag features.")

readings = (
    supabase.table("live_readings")
    .select("*")
    .eq("city", city)
    .order("recorded_at", desc=True)
    .limit(48)
    .execute()
    .data
)
preds = (
    supabase.table("predictions")
    .select("*")
    .eq("city", city)
    .order("target_hour", desc=True)
    .limit(48)
    .execute()
    .data
)

if readings and preds:
    df_read = pd.DataFrame(readings).sort_values("recorded_at")
    df_pred = pd.DataFrame(preds).sort_values("target_hour")

    latest_read = df_read.iloc[-1]
    latest_pred = df_pred.iloc[-1]
    delta_aqi = round(latest_pred["predicted_aqi"] - latest_read["us_aqi"], 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observed US AQI", f"{latest_read['us_aqi']:.0f}")
    c2.metric("Predicted AQI (+1 Hr)", f"{latest_pred['predicted_aqi']:.1f}", delta=f"{delta_aqi:+.1f} AQI", delta_color="inverse")
    c3.metric("Predicted Health Risk", latest_pred["risk_category"])
    c4.metric("Live PM2.5 (µg/m³)", f"{latest_read['pm2_5']:.1f}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_read["recorded_at"], y=df_read["us_aqi"],
        mode="lines+markers", name="Observed AQI", line=dict(color="#1f77b4", width=2)
    ))
    fig.add_trace(go.Scatter(
        x=df_pred["target_hour"], y=df_pred["predicted_aqi"],
        mode="lines+markers", name="ML Predicted AQI", line=dict(color="#ff7f0e", width=2, dash="dash")
    ))
    fig.update_layout(
        title=f"{city} — Observed vs. ML Predicted US AQI",
        xaxis_title="Timestamp (UTC)",
        yaxis_title="US AQI",
        hovermode="x unified",
        height=420
    )
    st.plotly_chart(fig, use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Latest Weather & Pollutant Snapshot")
        st.write(f"- **PM10:** {latest_read['pm10']} µg/m³")
        st.write(f"- **Nitrogen Dioxide (NO₂):** {latest_read['no2']} µg/m³")
        st.write(f"- **Temperature:** {latest_read['temperature']} °C | **Humidity:** {latest_read['humidity']}%")
        st.write(f"- **Wind Speed:** {latest_read['wind_speed']} km/h")

    with col_right:
        st.subheader("Recent Database Logs")
        st.dataframe(df_read[["recorded_at", "us_aqi", "pm2_5", "temperature", "wind_speed"]].tail(8), use_container_width=True)
else:
    st.warning("No records found yet. Run `python scripts/ingest_and_predict.py` once to populate your database!")