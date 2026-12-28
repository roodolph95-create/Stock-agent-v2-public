import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from datetime import datetime
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

st.set_page_config(
    page_title="Stock Agent | Signals",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown("""
<style>
:root { color-scheme: dark; }
.block-container { padding-top: 1rem; padding-bottom: 2rem; max-width: 1100px; }
[data-testid="stAppViewContainer"] { background: #0b1220; }
[data-testid="stHeader"] { background: rgba(11,18,32,0.9); }
.hero { background: linear-gradient(135deg,#13233d,#102b2a); border:1px solid #29415b;
        border-radius:18px; padding:18px 20px; margin-bottom:14px; }
.hero h1 { margin:0; font-size:1.65rem; color:#f4f7fb; }
.hero p { margin:.35rem 0 0; color:#a9b9cc; font-size:.92rem; }
.metric { background:#111d30; border:1px solid #263750; border-radius:14px; padding:13px 15px; min-height:92px; }
.metric .k { color:#9fb0c5; font-size:.78rem; }
.metric .v { color:#f4f7fb; font-size:1.35rem; font-weight:700; margin-top:5px; }
.signal { border-radius:14px; padding:15px; border:1px solid #29415b; background:#111d30; margin:.4rem 0; }
.signal.buy { border-left:5px solid #22c55e; }
.signal.watch { border-left:5px solid #eab308; }
.signal.none { border-left:5px solid #64748b; }
.smallmuted { color:#9fb0c5; font-size:.83rem; }
div[data-testid="stButton"] button { border-radius:12px; min-height:2.8rem; font-weight:650; }
@media (max-width: 640px) {
 .block-container { padding-left: .8rem; padding-right: .8rem; }
 .hero h1 { font-size:1.35rem; }
 h2 { font-size:1.2rem !important; }
}
</style>
""", unsafe_allow_html=True)

DEFAULT_SYMBOLS = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMD"]

def fetch_bars(symbol: str) -> pd.DataFrame:
    data = yf.download(symbol, period="5d", interval="5m", auto_adjust=True,
                       progress=False, prepost=False, threads=False)
    if data is None or data.empty:
        raise RuntimeError("No candles returned by the market-data provider.")
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.dropna(subset=["Open", "High", "Low", "Close", "Volume"]).copy()
    # Discard the most recent candle because it may still be forming.
    if len(data) > 1:
        data = data.iloc[:-1]
    return indicators(data)

def indicators(df):
    df = df.copy()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
    typical = (df["High"] + df["Low"] + df["Close"]) / 3
    dates = pd.Series(df.index.date, index=df.index)
    cum_pv = (typical * df["Volume"]).groupby(dates).cumsum()
    cum_vol = df["Volume"].groupby(dates).cumsum().replace(0, np.nan)
    df["VWAP"] = cum_pv / cum_vol
    delta = df["Close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["RSI"] = 100 - 100/(1+rs)
    prev = df["Close"].shift(1)
    tr = pd.concat([(df["High"]-df["Low"]), (df["High"]-prev).abs(),
                    (df["Low"]-prev).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()
    df["VOL_AVG20"] = df["Volume"].rolling(20).mean()
    return df

def analyze(symbol, capital, risk_pct, allocation_pct):
    df = fetch_bars(symbol)
    if len(df) < 30:
        return df, {"symbol":symbol, "signal":"NO TRADE", "reason":"Not enough completed candles."}
    last, prev = df.iloc[-1], df.iloc[-2]
    fields = ["EMA9","EMA21","VWAP","RSI","ATR","VOL_AVG20"]
    if last[fields].isna().any():
        return df, {"symbol":symbol, "signal":"NO TRADE", "reason":"Indicators are not ready."}
    checks = {
        "EMA 9 above EMA 21": bool(last.EMA9 > last.EMA21),
        "Price above VWAP": bool(last.Close > last.VWAP),
        "RSI between 50 and 70": bool(50 <= last.RSI <= 70),
        "Volume at least 1.2× 20-bar average": bool(last.Volume >= 1.2 * last.VOL_AVG20),
        "Close above previous candle high": bool(last.Close > prev.High),
    }
    passed = sum(checks.values())
    if not all(checks.values()):
        failed = [k for k,v in checks.items() if not v]
        return df, {
            "symbol":symbol, "signal":"NO TRADE", "price":float(last.Close),
            "rsi":float(last.RSI), "checks":checks, "score":passed,
            "reason":"Waiting for: " + "; ".join(failed)
        }
    entry = float(last.Close)
    stop = entry - 1.5 * float(last.ATR)
    per_share = entry - stop
    risk_budget = capital * risk_pct / 100
    max_value = capital * allocation_pct / 100
    shares = min(int(risk_budget // per_share), int(max_value // entry)) if per_share > 0 else 0
    if shares < 1:
        return df, {"symbol":symbol, "signal":"WATCH — SIZE TOO SMALL",
                    "price":entry, "stop":stop, "checks":checks, "score":passed,
                    "reason":"One whole share exceeds the configured risk or allocation limit."}
    return df, {
        "symbol":symbol, "signal":"BUY WATCH", "price":entry, "entry":entry,
        "stop":stop, "target":entry + 2*per_share, "shares":shares,
        "risk":shares*per_share, "position":shares*entry, "rsi":float(last.RSI),
        "checks":checks, "score":passed,
        "bar_time":str(df.index[-1]), "reason":"All setup conditions passed. Manual review required."
    }

def money(x):
    return f"${x:,.2f}" if x is not None and pd.notna(x) else "—"

st.markdown("""
<div class="hero">
  <h1>📈 Stock Agent</h1>
  <p>Day-trading signal dashboard · US equities · Manual execution only</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Account & strategy")
    capital = st.number_input("Account model ($)", min_value=500, max_value=1000, value=750, step=50)
    risk_pct = st.select_slider("Risk budget per trade", options=[0.25,0.5,0.75,1.0], value=0.5, format_func=lambda x:f"{x:.2f}%")
    allocation_pct = st.select_slider("Max account allocation per position", options=[10,15,20,25], value=20, format_func=lambda x:f"{x}%")
    daily_limit_pct = st.select_slider("Daily loss threshold (planning only)", options=[0.5,1.0,1.5,2.0], value=1.0, format_func=lambda x:f"{x:.1f}%")
    symbols_text = st.text_input("Watchlist (comma-separated)", ",".join(DEFAULT_SYMBOLS))
    st.caption("The daily loss threshold is displayed as a guardrail; this signals-only version does not track realized P&L or enforce a live lockout.")

symbols = list(dict.fromkeys(s.strip().upper() for s in symbols_text.split(",") if s.strip()))
symbols = symbols[:15]

risk_budget = capital * risk_pct / 100
daily_limit = capital * daily_limit_pct / 100
m1,m2,m3 = st.columns(3)
for col, label, value in [
    (m1,"Account model",money(capital)),
    (m2,"Risk budget / setup",money(risk_budget)),
    (m3,"Daily loss threshold",money(daily_limit)),
]:
    col.markdown(f'<div class="metric"><div class="k">{label}</div><div class="v">{value}</div></div>', unsafe_allow_html=True)

st.write("")
left, right = st.columns([1,1])
with left:
    run_scan = st.button("🔎 Scan watchlist", use_container_width=True, type="primary")
with right:
    st.caption("5-minute candles · Last completed candle only · Data may be delayed")

if "results" not in st.session_state:
    st.session_state.results = {}
if "frames" not in st.session_state:
    st.session_state.frames = {}

if run_scan:
    results, frames = {}, {}
    progress = st.progress(0, text="Scanning watchlist…")
    for i, symbol in enumerate(symbols):
        try:
            frame, result = analyze(symbol, capital, risk_pct, allocation_pct)
            results[symbol] = result
            frames[symbol] = frame
        except Exception as e:
            results[symbol] = {"symbol":symbol, "signal":"DATA ERROR", "reason":str(e)}
        progress.progress((i+1)/max(len(symbols),1), text=f"Scanned {symbol}")
    st.session_state.results = results
    st.session_state.frames = frames
    st.session_state.scan_time = datetime.now(ET).strftime("%b %d, %Y · %I:%M:%S %p ET")
    progress.empty()

results = st.session_state.results
frames = st.session_state.frames

if not results:
    st.info("Your dashboard is ready. Tap **Scan watchlist** to fetch market candles and evaluate setups.")
else:
    st.caption(f"Last scan: {st.session_state.get('scan_time','—')} · {len(results)} symbols")
    buy_count = sum(r.get("signal") == "BUY WATCH" for r in results.values())
    no_trade = sum(r.get("signal") == "NO TRADE" for r in results.values())
    c1,c2,c3 = st.columns(3)
    c1.metric("Buy watch", buy_count)
    c2.metric("No trade", no_trade)
    c3.metric("Symbols scanned", len(results))

    st.subheader("Signal board")
    for symbol, r in results.items():
        sig = r.get("signal","NO TRADE")
        cls = "buy" if sig == "BUY WATCH" else ("watch" if "WATCH" in sig else "none")
        st.markdown(f'<div class="signal {cls}"><b>{symbol}</b> &nbsp; <b>{sig}</b><br><span class="smallmuted">{r.get("reason","")}</span></div>', unsafe_allow_html=True)
        with st.expander(f"{symbol} · Signal details", expanded=(sig=="BUY WATCH")):
            if "price" in r:
                st.write(f"Latest completed close: **{money(r.get('price'))}**")
            if "checks" in r:
                for check, passed in r["checks"].items():
                    st.write(("✅ " if passed else "⬜ ") + check)
            if sig == "BUY WATCH":
                a,b,c = st.columns(3)
                a.metric("Entry reference", money(r["entry"]))
                b.metric("Stop reference", money(r["stop"]))
                c.metric("2R target", money(r["target"]))
                d,e,f = st.columns(3)
                d.metric("Shares (max)", str(r["shares"]))
                e.metric("Planned risk", money(r["risk"]))
                f.metric("Position value", money(r["position"]))
                st.caption("These are hypothetical reference levels based on the last completed candle, not live executable orders. Gaps, slippage and fees can change actual results.")
            if symbol in frames and not frames[symbol].empty:
                chart_df = frames[symbol].tail(60)
                fig = go.Figure()
                fig.add_trace(go.Candlestick(x=chart_df.index, open=chart_df.Open, high=chart_df.High,
                                             low=chart_df.Low, close=chart_df.Close, name="Price"))
                fig.add_trace(go.Scatter(x=chart_df.index,y=chart_df.EMA9,name="EMA 9",line=dict(width=1.5)))
                fig.add_trace(go.Scatter(x=chart_df.index,y=chart_df.EMA21,name="EMA 21",line=dict(width=1.5)))
                fig.add_trace(go.Scatter(x=chart_df.index,y=chart_df.VWAP,name="VWAP",line=dict(width=1.5,dash="dot")))
                fig.update_layout(template="plotly_dark", height=340, margin=dict(l=5,r=5,t=20,b=5),
                                  xaxis_rangeslider_visible=False, legend_orientation="h",
                                  legend_y=1.05, paper_bgcolor="#111d30", plot_bgcolor="#111d30")
                st.plotly_chart(fig, use_container_width=True)
                if "rsi" in r:
                    st.caption(f"RSI (14): {r['rsi']:.1f} · Completed candle: {r.get('bar_time','—')}")

st.divider()
st.subheader("How the starter strategy decides")
st.markdown("""
A **BUY WATCH** requires all five conditions on the latest completed 5-minute candle:

1. EMA 9 above EMA 21.
2. Price above session VWAP.
3. RSI between 50 and 70.
4. Volume at least 1.2× its 20-candle average.
5. Close above the prior candle's high.

The proposed stop reference is 1.5× ATR below the reference entry; the target is 2R. If whole-share sizing cannot fit the risk budget and allocation cap, the agent does not issue a BUY WATCH.
""")

st.warning("""
**Important limitations:** This is an experimental rule-based scanner, not a trained predictive AI model. Yahoo Finance data can be delayed, incomplete, adjusted, or unavailable; verify every quote with your broker. No backtest or profitability claim is implied. The app does not submit orders, monitor fills, track actual daily P&L, or enforce a daily loss lock. Avoid using signals alone as a basis for live trades.
""")
st.caption("Educational software · Signals only · Not investment advice")
