"""Streamlit front end for the Citi Bike demand & rebalancing API.

Run:  streamlit run app/streamlit_app.py     (API must be running; set API_URL if not on :8000)
"""
import os
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

API = os.environ.get("API_URL", "http://127.0.0.1:8000")
WINDOW_LABEL = {"AM": "Morning rush (06-10)", "PM": "Evening rush (16-20)"}

st.set_page_config(page_title="Citi Bike Rebalancing", page_icon="🚲", layout="wide")


@st.cache_data(ttl=300)
def get(path: str, **params):
    r = requests.get(f"{API}{path}", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


try:
    dates = get("/dates")
except Exception:
    st.error(f"Cannot reach the API at {API}. Start it with `uvicorn api.main:app` and refresh.")
    st.stop()

FIRST, LAST = date.fromisoformat(dates["first"]), date.fromisoformat(dates["last"])
DEFAULT_DAY = min(max(date(2025, 2, 12), FIRST), LAST)  # stay inside the backtest range after a retrain

st.title("🚲 Citi Bike demand forecasting & rebalancing")
st.caption(f"Backtest on held-out days ({FIRST:%b %d, %Y} to {LAST:%b %d, %Y}). Forecasts are day-ahead: they use only data from 24h earlier. "
           "'Actual' is shown only to check how the forecast did.")

tab_map, tab_station, tab_perf = st.tabs(["Rebalancing map", "Station forecast", "Model performance"])

# ---------------- rebalancing map ----------------
with tab_map:
    c1, c2, c3 = st.columns([1, 1, 1])
    day = c1.date_input("Date", value=DEFAULT_DAY, min_value=FIRST, max_value=LAST, key="map_date")
    window = c2.radio("Window", ["AM", "PM"], format_func=WINDOW_LABEL.get, horizontal=True)
    top_k = c3.slider("Stations per truck run (K)", 5, 40, 15)

    plan = get("/rebalance", date=str(day), window=window, top_k=top_k)
    allst = pd.DataFrame(get("/rebalance/map", date=str(day), window=window))
    restock = pd.DataFrame(plan["restock"])
    remove = pd.DataFrame(plan["remove"])

    k1, k2, k3 = st.columns(3)
    k1.metric("Stations needing bikes (forecast)", f"{(allst.predicted_net <= -8).sum()}", help="Net flow <= -8 over the window")
    k2.metric(f"Restock picks that were truly top-{top_k} drains", f"{plan['backtest_hits_restock']} / {top_k}")
    k3.metric(f"Removal picks that were truly top-{top_k} fills", f"{plan['backtest_hits_remove']} / {top_k}")

    allst["kind"] = "other"
    allst.loc[allst.station_id.isin(restock.station_id), "kind"] = "RESTOCK (bring bikes)"
    allst.loc[allst.station_id.isin(remove.station_id), "kind"] = "REMOVE (take bikes away)"
    lim = max(20, float(allst.predicted_net.abs().quantile(0.98)))
    allst["size"] = allst.predicted_net.abs().clip(upper=lim) + 3
    fig = px.scatter_mapbox(
        allst, lat="lat", lon="lng", color="predicted_net", size="size", size_max=18, zoom=11.2,
        color_continuous_scale="RdBu", range_color=(-lim, lim), mapbox_style="open-street-map",
        hover_name="station_name", hover_data={"predicted_net": ":.0f", "actual_net": ":.0f", "lat": False, "lng": False, "size": False},
        labels={"predicted_net": "Forecast net flow"}, height=620)
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0), coloraxis_colorbar=dict(title="Forecast<br>net bikes", len=0.6))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Net flow = arrivals - departures over the window. 🔴 red = drains (needs bikes), 🔵 blue = fills up (needs bikes removed). "
               "Hover a station to compare the forecast with what actually happened.")

    ca, cb = st.columns(2)
    cols = {"station_name": "Station", "predicted_net": "Forecast", "baseline_net": "4-wk avg", "actual_net": "Actual"}
    ca.subheader(f"🔴 Restock first (top {top_k})")
    ca.dataframe(restock[list(cols)].rename(columns=cols), hide_index=True, use_container_width=True)
    cb.subheader(f"🔵 Remove bikes from (top {top_k})")
    cb.dataframe(remove[list(cols)].rename(columns=cols), hide_index=True, use_container_width=True)

# ---------------- station forecast ----------------
with tab_station:
    stations = pd.DataFrame(get("/stations")).sort_values("station_name")
    c1, c2 = st.columns([2, 1])
    name = c1.selectbox("Station", stations.station_name.tolist(), index=int(stations.station_name.tolist().index("W 21 St & 6 Ave"))
                        if "W 21 St & 6 Ave" in stations.station_name.values else 0)
    day2 = c2.date_input("Date", value=DEFAULT_DAY, min_value=FIRST, max_value=LAST, key="station_date")
    sid = stations.loc[stations.station_name == name, "station_id"].iloc[0]
    f = get("/forecast/hourly", station_id=sid, date=str(day2))
    pts = pd.DataFrame(f["points"])
    for label, fc, base, act in [("Departures (bikes taken)", "dep_forecast", "dep_baseline", "dep_actual"),
                                 ("Arrivals (bikes returned)", "arr_forecast", "arr_baseline", "arr_actual")]:
        fig2 = go.Figure()
        fig2.add_bar(x=pts.hour, y=pts[act], name="Actual", marker_color="#c9ced6")
        fig2.add_scatter(x=pts.hour, y=pts[base], name="4-week same-hour avg", mode="lines", line=dict(dash="dot", color="#8a94a6"))
        fig2.add_scatter(x=pts.hour, y=pts[fc], name="Model forecast", mode="lines+markers", line=dict(color="#e4572e", width=3))
        fig2.update_layout(title=label, xaxis_title="Hour of day", yaxis_title="Trips", height=340,
                           margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fig2, use_container_width=True)
    mae_m, mae_b = (pts.dep_forecast - pts.dep_actual).abs().mean(), (pts.dep_baseline - pts.dep_actual).abs().mean()
    st.caption(f"This day, departures MAE: model {mae_m:.2f} vs 4-week average {mae_b:.2f} trips per hour.")

# ---------------- performance ----------------
with tab_perf:
    info = get("/model-info")
    st.subheader("Hourly departures (test: Jan-Feb 2025, 400 stations)")
    hd = pd.DataFrame(info["hourly_departures"])
    st.dataframe(hd, hide_index=True, use_container_width=True)
    if info.get("rolling_hourly"):
        st.subheader("Does the gain hold across months? Rolling-origin backtest")
        ro = pd.DataFrame(info["rolling_hourly"])
        figr = go.Figure()
        for col, lo_c, hi_c, label, color in [("gain", "ci_lo", "ci_hi", "Observed weather", "#8a94a6"),
                                               ("gain_fc", "ci_lo_fc", "ci_hi_fc", "Day-ahead forecast weather (realistic)", "#e4572e")]:
            if col in ro:
                figr.add_bar(x=ro.fold, y=ro[col] * 100, name=label, marker_color=color,
                             error_y=dict(type="data", symmetric=False, array=(ro[hi_c] - ro[col]) * 100,
                                          arrayminus=(ro[col] - ro[lo_c]) * 100))
        figr.update_layout(barmode="group", xaxis_title="Test month", yaxis_title="MAE reduction vs 4-week baseline (%)",
                           title="Each month is forecast by a model trained only on earlier data (95% CI over days)",
                           legend=dict(orientation="h", y=-0.3), margin=dict(l=10, r=10, t=50, b=10))
        st.plotly_chart(figr, use_container_width=True)
    st.subheader("Rush-hour net flow & top-20 picks")
    rb = pd.DataFrame(info["rebalancing"])
    st.dataframe(rb, hide_index=True, use_container_width=True)
    fig3 = px.bar(rb, x="window", y="net_MAE", color="model", barmode="group", title="Net-flow error by window (lower is better)")
    st.plotly_chart(fig3, use_container_width=True)
    st.caption("Random top-20 precision would be 0.05. Net flow is a proxy for shortages: trip data does not reveal how many bikes are docked.")
