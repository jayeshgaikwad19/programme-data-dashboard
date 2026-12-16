"""Streamlit dashboard.   streamlit run app.py   (run the pipeline first, see README)"""
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Programme Data Dashboard (synthetic data)", layout="wide")
st.title("Programme Data Dashboard")
st.caption("Practice project built on SYNTHETIC data. Not real programme data.")


@st.cache_data
def load():
    df = pd.read_csv("clean_data.csv", parse_dates=["week_start"])
    fc = pd.read_csv("forecasts.csv", parse_dates=["week_start"])
    metrics = pd.read_csv("metrics.csv")
    return df, fc, metrics


try:
    df, fc, metrics = load()
except FileNotFoundError:
    st.error("Data files not found. Run: python generate_data.py && python clean.py && python forecast.py")
    st.stop()

districts = sorted(df["district"].unique())
chosen = st.sidebar.multiselect("Districts", districts, default=districts)
start, end = st.sidebar.date_input(
    "Date range", (df["week_start"].min().date(), df["week_start"].max().date()))
view = df[df["district"].isin(chosen) & df["week_start"].between(pd.Timestamp(start), pd.Timestamp(end))]

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total cases", f"{int(view['cases'].sum()):,}")
c2.metric("Avg weekly cases / district", f"{view['cases'].mean():.1f}" if len(view) else "0")
c3.metric("Districts shown", len(chosen))
c4.metric("Imputed data points", int(view["was_imputed"].sum()))

st.subheader("Weekly cases by district")
st.plotly_chart(px.line(view, x="week_start", y="cases", color="district"), width="stretch")

st.subheader("Total cases by district")
totals = view.groupby("district", as_index=False)["cases"].sum().sort_values("cases", ascending=False)
st.plotly_chart(px.bar(totals, x="district", y="cases"), width="stretch")

st.subheader("Forecast vs actual (last 12 weeks held out)")
d = st.selectbox("District", districts)
sub = fc[fc["district"] == d]
st.plotly_chart(px.line(sub, x="week_start", y="forecast", color="model").add_scatter(
    x=sub[sub["model"] == "holt_winters"]["week_start"],
    y=sub[sub["model"] == "holt_winters"]["actual"], name="actual", mode="lines+markers"),
    width="stretch")

st.subheader("Forecast accuracy (average over districts)")
summary = metrics.groupby("model")[["RMSE", "MAPE_pct"]].mean().round(2).reset_index()
st.dataframe(summary, hide_index=True)
st.caption("Lower is better. Holt-Winters is only useful if it beats the simple baselines.")

with st.expander("Data quality audit"):
    st.markdown(open("audit_report.md").read())
