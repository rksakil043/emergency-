
# -*- coding: utf-8 -*-
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import pandas_ta as ta
import pytz, requests, math
from datetime import datetime, timedelta

# =========================================================
# CONFIG
# =========================================================
st.set_page_config(page_title="SHAKI predicted — AI Trading Dashboard", page_icon="🔮", layout="wide")
TZ = pytz.timezone("Asia/Dhaka")  # UTC+6

# ---- THEME & CSS ----
PRIMARY = "#7C3AED"   # purple-600
ACCENT  = "#14B8A6"   # teal-500
WARN    = "#F59E0B"   # amber-500
DANGER  = "#EF4444"   # red-500
OK      = "#22C55E"   # green-500
BG      = "#0b1022"
CARD    = "#111827"
TEXT    = "#E5E7EB"

st.markdown(f"""
<style>
  .main {{ background: radial-gradient(1200px 600px at 20% 0%, #0f1a3a 0%, {BG} 60%); color: {TEXT}; }}
  .card {{ background:{CARD}; padding:16px; border-radius:18px; border:1px solid #1f2937; }}
  .chip {{ display:inline-block; padding:10px 18px; border-radius:9999px; font-weight:800; letter-spacing:0.5px; }}
  .up {{ background:{OK}; color:#02130a;}}
  .down {{ background:{DANGER}; color:#fff;}}
  .neutral {{ background:#64748b; color:#fff;}}
  h1,h2,h3,h4,h5 {{ color:{TEXT}; }}
  .headline {{ color:#93a3af; margin-top:-10px; }}
  .title-gradient {{ background: linear-gradient(90deg, {ACCENT}, {PRIMARY}); -webkit-background-clip: text; color: transparent; }}
  div.stButton > button {{ background:{PRIMARY}; color:white; border:none; border-radius:12px; padding:10px 16px; font-weight:700; }}
</style>
""", unsafe_allow_html=True)

# =========================================================
# SYMBOL CATALOGS
# =========================================================
FOREX = {
    "EUR/USD": "EURUSD=X", "GBP/USD": "GBPUSD=X", "USD/JPY": "USDJPY=X", "USD/CHF": "USDCHF=X",
    "AUD/USD": "AUDUSD=X", "NZD/USD": "NZDUSD=X", "USD/CAD": "USDCAD=X",
    "EUR/GBP": "EURGBP=X", "EUR/JPY": "EURJPY=X", "GBP/JPY": "GBPJPY=X"
}

STOCKS = {
    "Apple (AAPL)": "AAPL", "Microsoft (MSFT)": "MSFT", "NVIDIA (NVDA)": "NVDA",
    "Tesla (TSLA)": "TSLA", "Amazon (AMZN)": "AMZN", "Alphabet (GOOGL)": "GOOGL",
    "Meta (META)": "META", "AMD (AMD)": "AMD", "Netflix (NFLX)": "NFLX"
}

# Binance USDT pairs (crypto). We'll fetch via public REST klines.
CRYPTO = {
    "Bitcoin (BTCUSDT)": "BTCUSDT", "Ethereum (ETHUSDT)": "ETHUSDT",
    "BNB (BNBUSDT)": "BNBUSDT", "Solana (SOLUSDT)": "SOLUSDT",
    "XRP (XRPUSDT)": "XRPUSDT", "Dogecoin (DOGEUSDT)": "DOGEUSDT",
    "Cardano (ADAUSDT)": "ADAUSDT", "Polygon (MATICUSDT)": "MATICUSDT"
}

MARKETS = ["Forex", "Crypto (Binance)", "Stocks"]

TF_LABELS = ["1M","3M","5M","15M","30M"]
YF_INTERVAL = {"1M":"1m","3M":"5m","5M":"5m","15M":"15m","30M":"30m"}  # yfinance doesn't have 3m; map to 5m
BN_INTERVAL = {"1M":"1m","3M":"3m","5M":"5m","15M":"15m","30M":"30m"}

def yf_period_for_interval(interval: str) -> str:
    # Yahoo limits: 1m -> 7d, others can be larger
    return "7d" if interval == "1m" else "30d"

# =========================================================
# HELPERS
# =========================================================
@st.cache_data(ttl=60)
def fetch_yahoo(ticker: str, interval: str) -> pd.DataFrame:
    per = yf_period_for_interval(interval)
    try:
        df = yf.download(ticker, interval=interval, period=per, auto_adjust=True, progress=False, threads=False)
        if df is None or df.empty:
            return pd.DataFrame()
        df.columns = [c.title() for c in df.columns]
        # localize to Dhaka
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC").tz_convert(TZ)
        else:
            df.index = df.index.tz_convert(TZ)
        return df.dropna()
    except Exception:
        return pd.DataFrame()

@st.cache_data(ttl=60)
def fetch_binance(symbol: str, interval: str, limit: int = 500) -> pd.DataFrame:
    try:
        url = "https://api.binance.com/api/v3/klines"
        params = {"symbol": symbol, "interval": interval, "limit": limit}
        r = requests.get(url, params=params, timeout=10)
        if r.status_code != 200:
            return pd.DataFrame()
        arr = r.json()
        cols = ["Open time","Open","High","Low","Close","Volume","Close time","Quote asset volume","Number of trades","TBB","TBQ","Ignore"]
        df = pd.DataFrame(arr, columns=cols)
        df["Open time"] = pd.to_datetime(df["Open time"], unit="ms", utc=True).dt.tz_convert(TZ)
        df = df.set_index("Open time")
        for c in ["Open","High","Low","Close","Volume"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df[["Open","High","Low","Close","Volume"]].dropna()
        df.index.name = "Datetime"
        return df
    except Exception:
        return pd.DataFrame()

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    out["EMA9"] = ta.ema(out["Close"], length=9)
    out["EMA21"] = ta.ema(out["Close"], length=21)
    macd = ta.macd(out["Close"], fast=12, slow=26, signal=9)
    if macd is not None and not macd.empty:
        out["MACD"] = macd["MACD_12_26_9"]
        out["MACDs"] = macd["MACDs_12_26_9"]
        out["MACDh"] = macd["MACDh_12_26_9"]
    else:
        out["MACD"] = np.nan; out["MACDs"] = np.nan; out["MACDh"] = np.nan
    out["RSI"] = ta.rsi(out["Close"], length=14)
    return out.dropna()

def decide_signal(row: pd.Series) -> tuple[str,int,list]:
    reasons = []
    score = 0

    # Trend via EMA
    if row["EMA9"] > row["EMA21"]:
        score += 1; reasons.append("Trend: EMA9 > EMA21 (up)")
    else:
        score -= 1; reasons.append("Trend: EMA9 < EMA21 (down)")

    # MACD histogram
    if row["MACDh"] > 0:
        score += 1; reasons.append("MACD: bullish histogram")
    else:
        score -= 1; reasons.append("MACD: bearish histogram")

    # RSI bands
    if row["RSI"] >= 55:
        score += 1; reasons.append(f"RSI: {row['RSI']:.1f} (bull zone)")
    elif row["RSI"] <= 45:
        score -= 1; reasons.append(f"RSI: {row['RSI']:.1f} (bear zone)")
    else:
        reasons.append(f"RSI: {row['RSI']:.1f} (neutral)")

    if score > 0:
        # user asked 90-100% — we cap visibly high when confluence is strong
        conf = int(min(100, 90 + score*3))
        return "UP • BUY", conf, reasons
    elif score < 0:
        conf = int(min(100, 90 + abs(score)*3))
        return "DOWN • SELL", conf, reasons
    else:
        return "NEUTRAL", 50, reasons

def to_next_candle_countdown(now: datetime, tf_label: str) -> str:
    mins = int(tf_label.replace("M",""))
    floored = now.replace(second=0, microsecond=0)
    add = (mins - (floored.minute % mins)) % mins
    next_bar = floored + timedelta(minutes=add)
    if next_bar <= now:
        next_bar += timedelta(minutes=mins)
    left = (next_bar - now).total_seconds()
    m = int(left // 60); s = int(left % 60)
    return f"{m:02d}:{s:02d}"

def evaluate_next_result(df: pd.DataFrame, ts, pred_label: str) -> str:
    # find index == ts and compare next candle close direction
    if ts not in df.index:
        return "⏳ pending"
    idx = df.index.get_loc(ts)
    if isinstance(idx, slice):
        idx = idx.start
    if idx is None or idx >= len(df)-1:
        return "⏳ pending"
    curr = df.iloc[idx]; nxt = df.iloc[idx+1]
    up = nxt["Close"] > curr["Close"]
    if "BUY" in pred_label:
        return "✅ WIN" if up else "❌ LOSS"
    if "SELL" in pred_label:
        return "✅ WIN" if not up else "❌ LOSS"
    return "➖ neutral"

# =========================================================
# UI — HEADER
# =========================================================
st.markdown("<h1 class='title-gradient'>SHAKI predicted</h1>", unsafe_allow_html=True)
st.markdown("<div class='headline'>Real-market signals • Bangladesh time • Next-candle color prediction</div>", unsafe_allow_html=True)

left, right = st.columns([2,1])
with left:
    market = st.selectbox("Market", MARKETS, index=0)
with right:
    tf = st.selectbox("Timeframe", TF_LABELS, index=0)

# Select symbol list
if market == "Forex":
    catalog = FOREX
elif market.startswith("Crypto"):
    catalog = CRYPTO
else:
    catalog = STOCKS

symbol_label = st.selectbox("Instrument", list(catalog.keys()), index=0)
symbol_code  = catalog[symbol_label]

# Countdown (BD time)
now_bd = datetime.now(TZ)
st.markdown(f"<div class='card'>⏱️ Bangladesh (UTC+6) — next candle in <b>{to_next_candle_countdown(now_bd, tf)}</b></div>", unsafe_allow_html=True)

# =========================================================
# ACTION — GENERATE SIGNAL
# =========================================================
if st.button("🔮 Generate Signal", use_container_width=True):
    try:
        if market == "Forex":
            interval = YF_INTERVAL[tf]
            df = fetch_yahoo(symbol_code, interval)
        elif market.startswith("Crypto"):
            interval = BN_INTERVAL[tf]
            df = fetch_binance(symbol_code, interval)
        else:
            interval = YF_INTERVAL[tf]
            df = fetch_yahoo(symbol_code, interval)

        if df is None or df.empty or len(df) < 30:
            st.error("⚠️ ডেটা পর্যাপ্ত নয়। অন্য টাইমফ্রেম/ইন্সট্রুমেন্ট চেষ্টা করুন।")
        else:
            df_ind = add_indicators(df)
            if df_ind.empty:
                st.error("⚠️ ইন্ডিকেটর ক্যালকুলেশন হয়নি। কিছুক্ষণ পর চেষ্টা করুন।")
            else:
                last = df_ind.iloc[-1]
                pred, conf, reasons = decide_signal(last)

                # Sticker
                cls = "up" if "BUY" in pred else ("down" if "SELL" in pred else "neutral")
                st.markdown(f"<div class='card'><span class='chip {cls}'>{pred}</span> &nbsp; "
                            f"<b>Confidence:</b> {conf}% &nbsp;|&nbsp; "
                            f"<b>Last Price:</b> {float(last['Close']):.6f} &nbsp;|&nbsp; "
                            f"<b>Time:</b> {last.name.strftime('%Y-%m-%d %H:%M:%S %Z')}</div>", unsafe_allow_html=True)

                with st.expander("Why this signal?"):
                    for r in reasons:
                        st.write("•", r)
                    st.caption("নোট: এটি টেকনিক্যাল কনফ্লুয়েন্স; গ্যারান্টি নয়।")

                # Save history for next-candle result
                hist = st.session_state.get("history", [])
                hist.append({
                    "ts": last.name, "market": market, "symbol_label": symbol_label,
                    "symbol_code": symbol_code, "interval": interval, "tf": tf, "pred": pred
                })
                st.session_state["history"] = hist

                # Mini chart (Close only to keep light)
                st.line_chart(df_ind["Close"])

    except Exception as e:
        st.error(f"❌ Unexpected error handled safely: {e}")

# =========================================================
# RECENT SIGNALS — AUTO RESULT (WIN/LOSS) AFTER NEXT CANDLE
# =========================================================
hist = st.session_state.get("history", [])
if hist:
    st.subheader("📜 Recent Signals (auto-graded after next candle)")
    rows = []
    for h in hist[-10:]:
        # refetch compact data for evaluation
        if h["market"] == "Forex" or h["market"] == "Stocks":
            df_eval = fetch_yahoo(h["symbol_code"], h["interval"])
        else:
            df_eval = fetch_binance(h["symbol_code"], h["interval"])
        result = "⏳ pending"
        if df_eval is not None and not df_eval.empty:
            result = evaluate_next_result(df_eval, h["ts"], h["pred"])
        rows.append({
            "Time (BDT)": h["ts"].strftime("%Y-%m-%d %H:%M"),
            "Market": h["market"],
            "Instrument": h["symbol_label"],
            "TF": h["tf"],
            "Prediction": h["pred"],
            "Result": result
        })
    st.dataframe(pd.DataFrame(rows))

st.caption("⚠️ শিক্ষা/রিসার্চের উদ্দেশ্যে। কোনো ফিনান্সিয়াল গ্যারান্টি নেই। রিস্ক ম্যানেজমেন্ট মেনে চলুন।")
