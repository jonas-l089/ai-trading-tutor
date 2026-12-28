import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from google import genai

st.set_page_config(page_title="AI Trading Tutor", layout="wide")
st.title("AI Trading Tutor & Chart-Analyst")

st.sidebar.header("Einstellungen")
symbol = st.sidebar.text_input("Ticker", value="BTC-EUR")
period = st.sidebar.selectbox("Zeitraum", ["1mo", "3mo", "6mo", "1y", "2y"], index=2)
interval = st.sidebar.selectbox("Intervall", ["1h", "1d", "1wk"], index=1)

df = yf.download(symbol, period=period, interval=interval, progress=False)

if df.empty:
    st.error("Keine Kursdaten gefunden. Prüfe den Ticker (z. B. BTC-EUR, AAPL, NVDA).")
    st.stop()

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

close = df["Close"]
ema50 = close.ewm(span=50, adjust=False).mean()
ema200 = close.ewm(span=200, adjust=False).mean()

delta = close.diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss = (-delta.clip(upper=0)).rolling(14).mean()
rs = gain / loss.replace(0, pd.NA)
rsi = 100 - (100 / (1 + rs))

fig = go.Figure()
fig.add_trace(
    go.Candlestick(
        x=df.index,
        open=df["Open"],
        high=df["High"],
        low=df["Low"],
        close=close,
        name="Kurs",
    )
)
fig.add_trace(go.Scatter(x=df.index, y=ema50, mode="lines", name="EMA 50"))
fig.add_trace(go.Scatter(x=df.index, y=ema200, mode="lines", name="EMA 200"))
fig.update_layout(height=520, xaxis_rangeslider_visible=False)
st.plotly_chart(fig, use_container_width=True)

col1, col2 = st.columns(2)
col1.metric("Letzter Kurs", f"{float(close.iloc[-1]):.2f}")
col2.metric("RSI (14)", f"{float(rsi.iloc[-1]):.1f}" if pd.notna(rsi.iloc[-1]) else "n/a")

st.subheader("KI-Chart-Erklärung")
if st.button("Chart erklären"):
    api_key = st.secrets.get("GEMINI_API_KEY", "")
    if not api_key:
        st.warning("Kein GEMINI_API_KEY in den Streamlit Secrets hinterlegt.")
    else:
        client = genai.Client(api_key=api_key)
        prompt = (
            f"Erkläre kurz und verständlich für Lernzwecke das Setup für {symbol} "
            f"({period}, {interval}). Letzter Kurs: {float(close.iloc[-1]):.2f}, "
            f"EMA50: {float(ema50.iloc[-1]):.2f}, EMA200: {float(ema200.iloc[-1]):.2f}, "
            f"RSI14: {float(rsi.iloc[-1]):.1f}. Keine Anlageberatung."
        )
        res = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
        st.write(res.text)
