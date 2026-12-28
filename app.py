import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import yfinance as yf
from google import genai

st.set_page_config(page_title="AI Trading Tutor", layout="wide")
st.title("AI Trading Tutor & Chart-Analyst")

ASSETS = {
    "Nvidia (NVDA)": "NVDA",
    "Apple (AAPL)": "AAPL",
    "Microsoft (MSFT)": "MSFT",
    "Alphabet (GOOGL)": "GOOGL",
    "Amazon (AMZN)": "AMZN",
    "Meta (META)": "META",
    "Tesla (TSLA)": "TSLA",
    "SAP (SAP.DE)": "SAP.DE",
    "Siemens (SIE.DE)": "SIE.DE",
    "Allianz (ALV.DE)": "ALV.DE",
    "Rheinmetall (RHM.DE)": "RHM.DE",
    "ASML (ASML.AS)": "ASML.AS",
    "MSCI World ETF (URTH)": "URTH",
    "S&P 500 ETF (SPY)": "SPY",
    "Bitcoin EUR (BTC-EUR)": "BTC-EUR",
    "Ethereum EUR (ETH-EUR)": "ETH-EUR",
}

st.sidebar.header("Asset & Chart")
filter_text = (
    st.sidebar.text_input("Auswahl filtern", value="", placeholder="z. B. SAP, Nvidia, BTC")
    .strip()
    .lower()
)
filtered_labels = [label for label in ASSETS if filter_text in label.lower()] or list(ASSETS.keys())
options = filtered_labels + ["Eigener Ticker…"]
selected_label = st.sidebar.selectbox("Asset auswählen", options, index=0)

if selected_label == "Eigener Ticker…":
    symbol = st.sidebar.text_input("Ticker eingeben", value="NVDA").strip().upper()
    display_name = symbol
else:
    symbol = ASSETS[selected_label]
    display_name = selected_label

period = st.sidebar.selectbox("Zeitraum", ["3mo", "6mo", "1y", "2y", "5y"], index=2)
interval = st.sidebar.selectbox("Intervall", ["1h", "1d", "1wk"], index=1)
swing_window = st.sidebar.slider("Swing-Sensitivität (Kerzen)", min_value=3, max_value=12, value=5)
show_fib = st.sidebar.checkbox("Fibonacci-Retracements (letzter Swing)", value=True)
show_levels = st.sidebar.checkbox("Key-Support/Resistance einzeichnen", value=True)

st.sidebar.header("Risiko-Rechner (Lernzwecke)")
account_size = st.sidebar.number_input("Test-Kapital", min_value=100.0, value=10000.0, step=500.0)
risk_pct = st.sidebar.slider("Risiko pro Trade (%)", min_value=0.25, max_value=5.0, value=1.0, step=0.25)
atr_mult = st.sidebar.slider("ATR-Stop-Multiplikator", min_value=1.0, max_value=4.0, value=1.5, step=0.25)
target_rr = st.sidebar.slider("Ziel-CRV (R:R)", min_value=1.0, max_value=5.0, value=2.0, step=0.5)


@st.cache_data(ttl=300)
def load_data(ticker: str, per: str, iv: str) -> pd.DataFrame:
    data = yf.download(ticker, period=per, interval=iv, progress=False, auto_adjust=False)
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    return data.dropna(subset=["Open", "High", "Low", "Close"])


if not symbol:
    st.warning("Bitte einen Ticker angeben oder ein Asset aus der Liste wählen.")
    st.stop()

df = load_data(symbol, period, interval)
if df.empty or len(df) < 30:
    st.error("Zu wenige oder keine Kursdaten gefunden. Prüfe Auswahl, Zeitraum und Intervall.")
    st.stop()

close = df["Close"].astype(float)
high = df["High"].astype(float)
low = df["Low"].astype(float)

ema20 = close.ewm(span=20, adjust=False).mean()
ema50 = close.ewm(span=50, adjust=False).mean()
ema200 = close.ewm(span=200, adjust=False).mean()

delta = close.diff()
gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
rs = gain / loss.replace(0, np.nan)
rsi = 100 - (100 / (1 + rs))

ema12 = close.ewm(span=12, adjust=False).mean()
ema26 = close.ewm(span=26, adjust=False).mean()
macd = ema12 - ema26
macd_signal = macd.ewm(span=9, adjust=False).mean()
macd_hist = macd - macd_signal

tr = pd.concat(
    [
        high - low,
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ],
    axis=1,
).max(axis=1)
atr14 = tr.rolling(14).mean()

# Swing-Pivots (ZigZag-light)
roll_max = high.rolling(swing_window * 2 + 1, center=True).max()
roll_min = low.rolling(swing_window * 2 + 1, center=True).min()
pivots = [(idx, "H", float(high.loc[idx])) for idx in df.index[high == roll_max]]
pivots += [(idx, "L", float(low.loc[idx])) for idx in df.index[low == roll_min]]
pivots.sort(key=lambda x: x[0])

clean_pivots = []
for p in pivots:
    if not clean_pivots or clean_pivots[-1][1] != p[1]:
        clean_pivots.append(p)
    else:
        prev = clean_pivots[-1]
        if (p[1] == "H" and p[2] > prev[2]) or (p[1] == "L" and p[2] < prev[2]):
            clean_pivots[-1] = p

last_pivots = clean_pivots[-7:]
swing_highs_vals = [p[2] for p in clean_pivots if p[1] == "H"][-3:]
swing_lows_vals = [p[2] for p in clean_pivots if p[1] == "L"][-3:]

last_close = float(close.iloc[-1])
last_ema20 = float(ema20.iloc[-1])
last_ema50 = float(ema50.iloc[-1])
last_ema200 = float(ema200.iloc[-1]) if len(df) >= 200 else np.nan
last_rsi = float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else np.nan
last_macd = float(macd.iloc[-1])
last_signal = float(macd_signal.iloc[-1])
last_hist = float(macd_hist.iloc[-1])
prev_hist = float(macd_hist.iloc[-2]) if len(macd_hist) >= 2 else last_hist
last_atr = float(atr14.iloc[-1]) if pd.notna(atr14.iloc[-1]) else np.nan

if np.isnan(last_ema200):
    trend_label = "EMA200 fehlt (<200 Kerzen)"
elif last_close > last_ema20 > last_ema50 > last_ema200:
    trend_label = "Stark bullisch (Stack)"
elif last_close < last_ema20 < last_ema50 < last_ema200:
    trend_label = "Stark bärisch (Stack)"
elif last_close > last_ema200:
    trend_label = "Über EMA 200 (gemischt)"
else:
    trend_label = "Unter EMA 200 (Druck)"

macd_state = (
    "Bullischer Impuls (Hist steigt)"
    if last_macd > last_signal and last_hist >= prev_hist
    else "Bärischer Impuls (Hist fällt)"
    if last_macd < last_signal and last_hist <= prev_hist
    else "Übergang / Konsolidierung"
)

fig = make_subplots(
    rows=3,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.05,
    row_heights=[0.62, 0.20, 0.18],
)

fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=high,
        low=low,
        close=close,
        name="Kurs",
    ),
    row=1,
    col=1,
)
fig.add_trace(go.Scatter(x=df.index, y=ema20, mode="lines", name="EMA 20"), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=ema50, mode="lines", name="EMA 50"), row=1, col=1)
if len(df) >= 200:
    fig.add_trace(go.Scatter(x=df.index, y=ema200, mode="lines", name="EMA 200"), row=1, col=1)

if last_pivots:
    fig.add_trace(
        go.Scatter(
            x=[p[0] for p in last_pivots],
            y=[p[2] for p in last_pivots],
            mode="lines+markers+text",
            text=[p[1] for p in last_pivots],
            textposition="top center",
            name="Swings (H/L)",
        ),
        row=1,
        col=1,
    )

if show_levels:
    for lvl in swing_highs_vals:
        fig.add_hline(y=lvl, row=1, col=1, line_dash="dash", opacity=0.45, annotation_text=f"R {lvl:.2f}")
    for lvl in swing_lows_vals:
        fig.add_hline(y=lvl, row=1, col=1, line_dash="dash", opacity=0.45, annotation_text=f"S {lvl:.2f}")

fib_levels = {}
if show_fib and len(last_pivots) >= 2:
    p_prev, p_last = last_pivots[-2], last_pivots[-1]
    swing_low_val = min(p_prev[2], p_last[2])
    swing_high_val = max(p_prev[2], p_last[2])
    diff = swing_high_val - swing_low_val
    for ratio in (0.382, 0.5, 0.618, 0.786):
        lvl = swing_high_val - diff * ratio
        fib_levels[f"Fib {ratio:.3f}"] = round(lvl, 4)
        fig.add_hline(
            y=lvl,
            row=1,
            col=1,
            line_dash="dot",
            annotation_text=f"Fib {ratio:.3f} ({lvl:.2f})",
            annotation_position="right",
        )

fig.add_trace(go.Bar(x=df.index, y=macd_hist, name="MACD Hist"), row=2, col=1)
fig.add_trace(go.Scatter(x=df.index, y=macd, mode="lines", name="MACD"), row=2, col=1)
fig.add_trace(go.Scatter(x=df.index, y=macd_signal, mode="lines", name="Signal"), row=2, col=1)

fig.add_trace(go.Scatter(x=df.index, y=rsi, mode="lines", name="RSI (14)"), row=3, col=1)
fig.add_hline(y=70, row=3, col=1, line_dash="dash", opacity=0.5)
fig.add_hline(y=30, row=3, col=1, line_dash="dash", opacity=0.5)

fig.update_layout(height=780, xaxis_rangeslider_visible=False, title=display_name)
st.plotly_chart(fig, use_container_width=True)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Letzter Kurs", f"{last_close:.2f}")
c2.metric("Trend", trend_label)
c3.metric("RSI (14)", f"{last_rsi:.1f}" if not np.isnan(last_rsi) else "n/a")
c4.metric("ATR (14)", f"{last_atr:.2f}" if not np.isnan(last_atr) else "n/a")
c5.metric("EMA 200", f"{last_ema200:.2f}" if not np.isnan(last_ema200) else "n/a")

# Risikomodell für Lernzwecke
risk_budget = account_size * (risk_pct / 100.0)
stop_dist = last_atr * atr_mult if not np.isnan(last_atr) else last_close * 0.03
stop_long = max(0.01, last_close - stop_dist)
target_long = last_close + stop_dist * target_rr
pos_units = risk_budget / stop_dist if stop_dist > 0 else 0.0
pos_value = pos_units * last_close

st.subheader("Setup- & Risiko-Snapshot (Lernmodell)")
r1, r2, r3, r4 = st.columns(4)
r1.metric("Risiko-Budget", f"{risk_budget:.2f}")
r2.metric("ATR-Stop (Long)", f"{stop_long:.2f}", delta=f"-{stop_dist:.2f}")
r3.metric(f"Ziel (1:{target_rr:.1f})", f"{target_long:.2f}")
r4.metric("Positionsgröße (ca.)", f"{pos_units
