from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

st.set_page_config(page_title="Quant Paper Trader", layout="wide")
st.title("📈 Quant & News Paper-Trading App")
st.caption("Educational virtual-money simulator using real NSE market prices (delayed ~15 min).")

ASSETS = {
    "NIFTYBEES.NS": {"base_weight": 0.55, "news_query": "Nifty 50 India stock market"},
    "GOLDBEES.NS":  {"base_weight": 0.35, "news_query": "Gold price India market"},
}
MACRO_TICKERS = ["^GSPC", "INR=X", "^INDIAVIX"]
tickers = list(ASSETS.keys())

# --- Sidebar Controls ---
with st.sidebar:
    st.header("⚙️ Risk Guardrails")
    stop_loss_pct = st.slider("Stop-Loss (%)", 2, 20, 8) / 100.0
    rebalance_band = st.slider("Rebalance Drift Band (%)", 1, 15, 4) / 100.0
    min_cash = st.slider("Minimum Cash Buffer (%)", 5, 40, 10) / 100.0
    if st.button("Reset Virtual ₹1,00,000"):
        st.session_state.clear()
        st.rerun()

# --- Initialize Virtual Portfolio in Session ---
if "portfolio" not in st.session_state:
    st.session_state.portfolio = {
        "starting_cash": 100000.0,
        "cash": 100000.0,
        "holdings": {t: 0 for t in tickers},
        "avg_buy": {t: 0.0 for t in tickers},
        "trades": [],
    }
state = st.session_state.portfolio

# --- Cached Market Data & Quant Engine ---
@st.cache_data(ttl=900)
def load_market_data():
    raw = yf.download(tickers + MACRO_TICKERS, period="2y", auto_adjust=True, progress=False, threads=False)
    return raw["Close"].dropna(axis=1, how="all").ffill()

@st.cache_data(ttl=900)
def analyze_asset(asset_ticker, news_query, df_all):
    price = df_all[asset_ticker].dropna()
    feat = pd.DataFrame(index=price.index)
    feat["ret_1d"] = price.pct_change(1)
    feat["ret_5d"] = price.pct_change(5)
    feat["ma_ratio"] = (price.rolling(10).mean() / price.rolling(50).mean()) - 1
    feat["vol_20"] = feat["ret_1d"].rolling(20).std()

    delta = price.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

    for m in MACRO_TICKERS:
        if m in df_all.columns:
            aligned = df_all[m].reindex(price.index).ffill()
            feat[f"{m}_lag"] = aligned.shift(1) if m == "^INDIAVIX" else aligned.pct_change(5).shift(1)

    feature_cols = list(feat.columns)
    future_price = price.shift(-5)
    feat["target"] = np.where(future_price.isna(), np.nan, (future_price > price).astype(float))

    latest_X = feat[feature_cols].dropna().iloc[[-1]]
    train_data = feat.dropna(subset=feature_cols + ["target"])
    X, y = train_data[feature_cols], train_data["target"].astype(int)

    split = int(len(X) * 0.80)
    eval_rf = RandomForestClassifier(n_estimators=150, max_depth=4, random_state=42)
    eval_rf.fit(X.iloc[:split], y.iloc[:split])
    test_acc = eval_rf.score(X.iloc[split:], y.iloc[split:])

    live_rf = RandomForestClassifier(n_estimators=150, max_depth=4, random_state=42)
    live_rf.fit(X, y)
    prob_up = float(live_rf.predict_proba(latest_X)[0][list(live_rf.classes_).index(1)]) if 1 in live_rf.classes_ else 0.5

    analyzer = SentimentIntensityAnalyzer()
    try:
        news_items = yf.Search(news_query, news_count=6).news or []
        titles = [n.get("title") or n.get("content", {}).get("title", "") for n in news_items]
        titles = [t for t in titles if t]
        news_score = float(np.mean([analyzer.polarity_scores(t)["compound"] for t in titles])) if titles else 0.0
    except Exception:
        titles, news_score = [], 0.0

    composite = (0.70 * prob_up) + (0.30 * ((news_score + 1.0) / 2.0))
    return prob_up, test_acc, float(latest_X["rsi_14"].iloc[0]), news_score, composite, titles[:3]

close_df = load_market_data()
prices = {t: float(close_df[t].iloc[-1]) for t in tickers}

# --- Compute Quant Signals ---
raw_weights = {}
signal_rows = []
all_headlines = {}

for t, cfg in ASSETS.items():
    prob_up, test_acc, rsi_val, news_score, comp, titles = analyze_asset(t, cfg["news_query"], close_df)
    all_headlines[t] = titles
    if comp >= 0.58:
        regime, w = "BULLISH", min(cfg["base_weight"] * 1.25, 0.65)
    elif comp <= 0.42:
        regime, w = "BEARISH", cfg["base_weight"] * 0.50
    else:
        regime, w = "NEUTRAL", cfg["base_weight"]
    raw_weights[t] = w
    signal_rows.append({
        "Asset": t, "Price (₹)": round(prices[t], 2), "Signal": regime,
        "ML Up Prob": f"{prob_up*100:.1f}%", "Test Acc": f"{test_acc*100:.1f}%",
        "RSI(14)": round(rsi_val, 1), "News Score": round(news_score, 2), "Quant Score": f"{comp*100:.1f}/100"
    })

max_invested = 1.0 - min_cash
total_raw = sum(raw_weights.values())
target_weights = {t: (w / total_raw) * max_invested for t, w in raw_weights.items()} if total_raw > max_invested else raw_weights

# --- Paper-Trade Execution Button ---
if st.button("🚀 Run Quant Paper Rebalance", type="primary"):
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    # 1. Hard-coded Stop-Loss
    for t in tickers:
        qty, avg_p = state["holdings"][t], state["avg_buy"][t]
        if qty > 0 and avg_p > 0 and ((prices[t] - avg_p) / avg_p) <= -stop_loss_pct:
            state["cash"] += qty * prices[t]
            state["trades"].append({"Time": now, "Action": "STOP-LOSS", "Asset": t, "Qty": qty, "Price": round(prices[t], 2)})
            state["holdings"][t], state["avg_buy"][t] = 0, 0.0

    # 2. Sell overweight assets first
    total_val = state["cash"] + sum(state["holdings"][t] * prices[t] for t in tickers)
    for t in tickers:
        diff = target_weights[t] - ((state["holdings"][t] * prices[t]) / total_val)
        if diff < -rebalance_band and state["holdings"][t] > 0:
            qty = min(state["holdings"][t], int((abs(diff) * total_val) // prices[t]))
            if qty > 0:
                state["cash"] += qty * prices[t]
                state["holdings"][t] -= qty
                state["trades"].append({"Time": now, "Action": "SELL", "Asset": t, "Qty": qty, "Price": round(prices[t], 2)})

    # 3. Buy underweight assets
    total_val = state["cash"] + sum(state["holdings"][t] * prices[t] for t in tickers)
    for t in tickers:
        diff = target_weights[t] - ((state["holdings"][t] * prices[t]) / total_val)
        if diff > rebalance_band:
            qty = int((diff * total_val) // prices[t])
            if qty > 0 and state["cash"] >= qty * prices[t]:
                prev_cost = state["holdings"][t] * state["avg_buy"][t]
                state["cash"] -= qty * prices[t]
                state["holdings"][t] += qty
                state["avg_buy"][t] = (prev_cost + qty * prices[t]) / state["holdings"][t]
                state["trades"].append({"Time": now, "Action": "BUY", "Asset": t, "Qty": qty, "Price": round(prices[t], 2)})

# --- Dashboard KPIs & Charts ---
total_value = state["cash"] + sum(state["holdings"][t] * prices[t] for t in tickers)
pnl = total_value - state["starting_cash"]

c1, c2, c3 = st.columns(3)
c1.metric("Virtual Portfolio Value", f"₹{total_value:,.2f}", f"₹{pnl:+,.2f}")
c2.metric("Virtual Cash Left", f"₹{state['cash']:,.2f}")
c3.metric("Total Paper Trades", len(state["trades"]))

st.subheader("Quant & News Signals")
st.dataframe(pd.DataFrame(signal_rows), use_container_width=True, hide_index=True)

st.subheader("1-Year Normalized Price Comparison (Base = 100)")
norm_prices = (close_df[tickers].tail(252) / close_df[tickers].tail(252).iloc[0]) * 100
st.line_chart(norm_prices)

with st.expander("📰 Latest Headlines Analyzed"):
    for t, headlines in all_headlines.items():
        st.markdown(f"**{t}**")
        for h in headlines:
            st.write(f"- {h}")

st.subheader("Paper Trade Log")
if state["trades"]:
    st.dataframe(pd.DataFrame(state["trades"]), use_container_width=True, hide_index=True)
else:
    st.info("Click 'Run Quant Paper Rebalance' above to execute your first simulated trades.")
