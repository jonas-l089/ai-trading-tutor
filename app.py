import streamlit as st
import yfinance as yf
import pandas as pd
import pandas_ta as ta
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import ollama

st.set_page_config(page_title="AI Trading Tutor", layout="wide")
st.title("📈 AI Trading Tutor & Chart-Analyst")
st.caption("100 % lokal · Technische Analyse + KI-Erklärung (kein echtes Trading, nur Lernen & Analyse)")

# --- Sidebar: Einstellungen ---
with st.sidebar:
    st.header("Einstellungen")
    ticker = st.text_input("Ticker (z. B. BTC-EUR, NVDA, MSFT, AAPL)", value="BTC-EUR").upper()
    period = st.selectbox("Zeitraum", ["3mo", "6mo", "1y", "2y"], index=2)
    interval = st.selectbox("Intervall", ["1d", "1h", "4h"], index=0)
    ollama_model = st.text_input("Lokales Ollama-Modell", value="qwen2.5")
    run_analysis = st.button("Analysieren & KI fragen", type="primary", use_container_width=True)

# --- Hilfsfunktionen ---
def load_data(symbol: str, p: str, i: str) -> pd.DataFrame:
    df = yf.download(symbol, period=p, interval=i, auto_adjust=True, progress=False)
    if df.empty:
        return df
    # MultiIndex bei neueren yfinance-Versionen abflachen
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["EMA50"] = ta.ema(df["Close"], length=50)
    df["EMA200"] = ta.ema(df["Close"], length=200)
    df["RSI"] = ta.rsi(df["Close"], length=14)
    macd = ta.macd(df["Close"])
    if macd is not None:
        df = pd.concat([df, macd], axis=1)
    bb = ta.bbands(df["Close"], length=20)
    if bb is not None:
        df = pd.concat([df, bb], axis=1)
    return df

def calc_fibonacci(df: pd.DataFrame) -> dict:
    high = float(df["High"].max())
    low = float(df["Low"].min())
    diff = high - low
    return {
        "High (0.0%)": high,
        "23.6%": high - 0.236 * diff,
        "38.2%": high - 0.382 * diff,
        "50.0%": high - 0.500 * diff,
        "61.8%": high - 0.618 * diff,
        "Low (100%)": low,
    }

def build_chart(df: pd.DataFrame, fib: dict, symbol: str) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.72, 0.28],
        subplot_titles=(f"{symbol} – Preis, EMAs & Fibonacci", "RSI (14)")
    )

    # Kerzenchart
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"],
            low=df["Low"], close=df["Close"], name="Kurs"
        ),
        row=1, col=1
    )

    # EMAs
    if df["EMA50"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA50"], name="EMA 50", line=dict(color="orange", width=1.5)), row=1, col=1)
    if df["EMA200"].notna().any():
        fig.add_trace(go.Scatter(x=df.index, y=df["EMA200"], name="EMA 200", line=dict(color="cyan", width=2)), row=1, col=1)

    # Wichtige Fibonacci-Level
    for level_name in ["38.2%", "50.0%", "61.8%"]:
        fig.add_hline(
            y=fib[level_name],
            line_dash="dot",
            line_color="rgba(200,200,200,0.4)",
            annotation_text=f"Fib {level_name} ({fib[level_name]:.2f})",
            annotation_position="top left",
            row=1, col=1
        )

    # RSI
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"], name="RSI 14", line=dict(color="violet", width=1.5)), row=2, col=1)
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)

    fig.update_layout(
        template="plotly_dark",
        height=680,
        xaxis_rangeslider_visible=False,
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

def ask_ai_tutor(symbol: str, summary: dict, model: str) -> str:
    prompt = f"""
Du bist ein erfahrener, sachlicher Trading-Tutor für Anfänger/Fortgeschrittene.
Analysiere das folgende Chart-Setup für {symbol} auf Deutsch.
Erkläre Fachbegriffe kurz und verständlich, damit der Nutzer beim Lesen lernt.

Aktuelle Kennzahlen:
- Aktueller Kurs: {summary['close']:.2f}
- EMA 50: {summary['ema50']}
- EMA 200: {summary['ema200']}
- RSI (14): {summary['rsi']:.1f}
- Fibonacci 38.2% / 50.0% / 61.8%: {summary['fib_382']:.2f} / {summary['fib_500']:.2f} / {summary['fib_618']:.2f}
- Perioden-Hoch / Tief: {summary['high']:.2f} / {summary['low']:.2f}

Strukturiere deine Antwort genau so:
1. **Marktlage in 2 Sätzen** (Trend & Momentum)
2. **Bull-Case** (Argumente für steigende Kurse)
3. **Bear-Case** (Risiken & Warnsignale)
4. **Lern-Tipp zum aktuellen Setup** (Erkläre den wichtigsten Indikator, der hier gerade auffällt)
5. **Setup-Einschätzung**: Ein Score von 0–100 + kurze Begründung (kein Anlageberatungs-Versprechen, rein analytisch).
"""
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}]
    )
    return response["message"]["content"]

# --- Hauptlogik ---
if run_analysis or "last_ticker" not in st.session_state:
    st.session_state["last_ticker"] = ticker
    with st.spinner(f"Lade Daten für {ticker}..."):
        df = load_data(ticker, period, interval)

    if df.empty:
        st.error(f"Keine Daten für '{ticker}' gefunden. Prüfe das Symbol (z. B. BTC-EUR, NVDA, MSFT).")
        st.stop()

    df = add_indicators(df)
    fib = calc_fibonacci(df)
    last = df.iloc[-1]

    # Kennzahlen oben anzeigen
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Kurs", f"{float(last['Close']):,.2f}")
    c2.metric("RSI (14)", f"{float(last['RSI']):.1f}" if pd.notna(last["RSI"]) else "–")
    c3.metric("EMA 50", f"{float(last['EMA50']):,.2f}" if pd.notna(last["EMA50"]) else "–")
    c4.metric("EMA 200", f"{float(last['EMA200']):,.2f}" if pd.notna(last["EMA200"]) else "–")

    # Chart
    st.plotly_chart(build_chart(df, fib, ticker), use_container_width=True)

    # Fibonacci-Tabelle
    with st.expander("📐 Fibonacci-Retracements (Details)"):
        fib_df = pd.DataFrame(
            [{"Level": k, "Preis": f"{v:,.2f}"} for k, v in fib.items()]
        )
        st.table(fib_df)

    # KI-Analyse nur auf Klick starten
    if run_analysis:
        summary = {
            "close": float(last["Close"]),
            "ema50": f"{float(last['EMA50']):.2f}" if pd.notna(last["EMA50"]) else "nicht genug Daten",
            "ema200": f"{float(last['EMA200']):.2f}" if pd.notna(last["EMA200"]) else "nicht genug Daten",
            "rsi": float(last["RSI"]) if pd.notna(last["RSI"]) else 50.0,
            "fib_382": fib["38.2%"],
            "fib_500": fib["50.0%"],
            "fib_618": fib["61.8%"],
            "high": fib["High (0.0%)"],
            "low": fib["Low (100%)"],
        }
        st.subheader(f"🤖 KI-Tutor Analyse ({ollama_model})")
        with st.spinner("Lokale KI analysiert das Setup..."):
            try:
                analysis = ask_ai_tutor(ticker, summary, ollama_model)
                st.markdown(analysis)
            except Exception as e:
                st.error(
                    f"Ollama konnte nicht erreicht werden: {e}\n\n"
                    f"Stelle sicher, dass Ollama läuft und das Modell installiert ist: `ollama pull {ollama_model}`"
                )
