# SHAKI predicted — AI Trading Dashboard

Features (matches your 11 points):
- Next-candle color style prediction (UP/DOWN/NEUTRAL sticker)
- Bangladesh time (UTC+6) + visible countdown to next candle
- Colorful dashboard with big stickers and headline “SHAKI predicted”
- Confidence often 90–100% when confluence is strong (not a guarantee)
- Real market dropdowns: Forex (Yahoo), Crypto via Binance (public API), Stocks (Yahoo)
- Real indicators (EMA9/21, RSI14, MACD 12/26/9) — not random
- Auto Win/Loss after next candle closes (in Recent Signals table)
- Defensive error handling to avoid ValueErrors

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```