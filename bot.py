import json
import os
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# --- 1. BOT CONFIGURATION (100% Virtual Paper-Trading Sandbox) ---
PORTFOLIO_FILE = "portfolio.json"
STARTING_CASH = 100000.0  # Virtual ₹1,00,000

WATCHLIST = {
    "NIFTYBEES.NS": "Nifty 50 India stock market",
    "GOLDBEES.NS":  "Gold price India market",
    "RELIANCE.NS":  "Reliance Industries stock India",
    "TCS.NS":       "TCS Tata Consultancy stock India",
    "HDFCBANK.NS":  "HDFC Bank stock India",
    "ICICIBANK.NS": "ICICI Bank stock India",
}
MACRO_TICKERS = ["^GSPC", "INR=X", "^INDIAVIX"]

TRAILING_STOP_PCT = 0.08     # Hard guardrail: sell if down 8% from peak price
MAX_WEIGHT_PER_ASSET = 0.25  # Guardrail: max 25% of portfolio in any single stock
MIN_CASH_BUFFER = 0.10       # Guardrail: always keep at least 10% virtual cash
REBALANCE_BAND = 0.04        # Avoid tiny churn trades (<4% drift)
COST_RATE = 0.0015           # Simulate 0.15% realistic Indian fees + slippage

IST = timezone(timedelta(hours=5, minutes=30))
NOW_IST = datetime.now(IST).strftime("%Y-%m-%d %H:%M IST")
TODAY_STR = datetime.now(IST).strftime("%Y-%m-%d")


# --- 2. LOAD OR INITIALIZE PORTFOLIO ---
def load_portfolio():
    if os.path.exists(PORTFOLIO_FILE):
        with open(PORTFOLIO_FILE, "r") as f:
            data = json.load(f)
        data.setdefault("peak_price", {})
        data.setdefault("equity_history", [])
        data.setdefault("latest_signals", {})
        return data
    return {
        "starting_cash": STARTING_CASH,
        "cash": STARTING_CASH,
        "holdings": {},
        "avg_buy": {},
        "peak_price": {},
        "trades": [],
        "equity_history": [],
        "latest_signals": {},
        "last_run": None,
    }


def extract_close_df(raw, expected_tickers):
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw
    elif "Close" in raw.columns:
        closes = raw[["Close"]].copy()
        if len(expected_tickers) == 1:
            closes.columns = [expected_tickers[0]]
    else:
        closes = raw
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=expected_tickers[0])
    return closes.dropna(axis=1, how="all").ffill()


def get_news_sentiment(query):
    analyzer = SentimentIntensityAnalyzer()
    scores = []
    rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        if r.status_code == 200:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:8]:
                title = (item.findtext("title") or "").strip()
                if title:
                    scores.append(analyzer.polarity_scores(title)["compound"])
    except Exception:
        pass
    return float(np.mean(scores)) if scores else 0.0


def make_boost_model():
    if HAS_XGB:
        return XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42
        )
    return GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)


def prob_of_one(model, X_row):
    if model is None:
        return 0.50
    classes = list(model.classes_)
    if 1 in classes:
        return float(model.predict_proba(X_row)[0][classes.index(1)])
    return 0.0


def analyze_ticker(ticker, close_df, macro_df, news_query):
    price = close_df[ticker].dropna()
    if len(price) < 90:
        return None

    feat = pd.DataFrame(index=price.index)
    feat["ret_1d"] = price.pct_change(1)
    feat["ret_5d"] = price.pct_change(5)
    feat["ret_20d"] = price.pct_change(20)
    feat["ma_ratio"] = (price.rolling(10).mean() / price.rolling(50).mean()) - 1
    feat["vol_20"] = feat["ret_1d"].rolling(20).std()

    delta = price.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

    for m in MACRO_TICKERS:
        if m in macro_df.columns:
            aligned = macro_df[m].reindex(price.index).ffill()
            feat[f"{m}_lag"] = aligned.shift(1) if m == "^INDIAVIX" else aligned.pct_change(5).shift(1)

    feature_cols = list(feat.columns)
    future_price = price.shift(-5)
    feat["target"] = pd.Series(
        np.where(future_price.isna(), np.nan, (future_price > price).astype(float)),
        index=price.index,
    )

    valid_latest = feat.dropna(subset=feature_cols)
    train = feat.dropna(subset=feature_cols + ["target"])
    if valid_latest.empty or len(train) < 50:
        return None

    X, y = train[feature_cols], train["target"].astype(int)
    if y.nunique() < 2:
        ens_prob = 0.50
    else:
        rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42).fit(X, y)
        gb = make_boost_model().fit(X, y)
        latest_X = valid_latest.iloc[[-1]][feature_cols]
        ens_prob = (prob_of_one(rf, latest_X) + prob_of_one(gb, latest_X)) / 2.0

    news_score = get_news_sentiment(news_query)
    composite = (0.72 * ens_prob) + (0.28 * ((news_score + 1.0) / 2.0))

    row = valid_latest.iloc[-1]
    vix = float(row["^INDIAVIX_lag"]) if "^INDIAVIX_lag" in row and pd.notna(row["^INDIAVIX_lag"]) else 15.0
    vol = float(row["vol_20"]) if pd.notna(row["vol_20"]) else 0.01
    high_vol = (vix >= 22.0) or (vol >= 0.025)

    if composite >= 0.56 and not high_vol:
        signal = "BULLISH"
        raw_weight = MAX_WEIGHT_PER_ASSET
    elif composite <= 0.44:
        signal = "BEARISH"
        raw_weight = 0.0
    else:
        signal = "NEUTRAL"
        raw_weight = 0.12 if not high_vol else 0.06

    return {
        "price": float(price.iloc[-1]),
        "ens_prob": round(ens_prob * 100, 1),
        "news_score": round(news_score, 2),
        "composite": round(composite * 100, 1),
        "signal": signal,
        "raw_weight": raw_weight,
    }


def main():
    print(f"=== Running Daily Quant Paper Bot ({NOW_IST}) ===")
    state = load_portfolio()
    tickers = list(WATCHLIST.keys())

    # Download 2 years of watchlist + macro prices in one call
    all_syms = tickers + MACRO_TICKERS
    raw = yf.download(all_syms, period="2y", auto_adjust=True, progress=False, threads=False)
    close_all = extract_close_df(raw, all_syms)

    valid_tickers = [t for t in tickers if t in close_all.columns]
    if not valid_tickers:
        raise RuntimeError("No market data downloaded. Aborting run safely.")

    macro_df = close_all[[m for m in MACRO_TICKERS if m in close_all.columns]]

    # 1. Generate AI + News Signals
    results = {}
    for t in valid_tickers:
        res = analyze_ticker(t, close_all, macro_df, WATCHLIST[t])
        if res:
            results[t] = res
            print(f"{t:13s} | ₹{res['price']:8.2f} | AI: {res['ens_prob']:5.1f}% | News: {res['news_score']:+.2f} | {res['signal']}")

    # Normalize target weights so total invested <= (1 - MIN_CASH_BUFFER)
    max_invested = 1.0 - MIN_CASH_BUFFER
    total_raw_w = sum(r["raw_weight"] for r in results.values())
    target_weights = {}
    for t, r in results.items():
        if total_raw_w > max_invested and total_raw_w > 0:
            target_weights[t] = (r["raw_weight"] / total_raw_w) * max_invested
        else:
            target_weights[t] = r["raw_weight"]

    # 2. Hard-Coded Trailing Stop-Loss Guardrail (Runs First)
    for t, r in results.items():
        qty = state["holdings"].get(t, 0)
        if qty > 0:
            cur_p = r["price"]
            peak_p = max(state["peak_price"].get(t, cur_p), cur_p)
            state["peak_price"][t] = peak_p
            if cur_p <= peak_p * (1.0 - TRAILING_STOP_PCT):
                proceeds = qty * cur_p * (1.0 - COST_RATE)
                state["cash"] += proceeds
                state["holdings"][t] = 0
                state["avg_buy"][t] = 0.0
                state["peak_price"].pop(t, None)
                state["trades"].append({
                    "Time": NOW_IST, "Action": "TRAILING STOP SELL",
                    "Asset": t, "Qty": qty, "Price (₹)": round(cur_p, 2)
                })
                target_weights[t] = 0.0  # Do not re-buy same day after stop-out
                print(f"  -> STOP-LOSS TRIGGERED: Sold {qty} {t} @ ₹{cur_p:.2f}")

    # 3. Execute SELLS before BUYS so freed virtual cash funds bullish picks
    def calc_total_value():
        h_val = sum(state["holdings"].get(t, 0) * results[t]["price"] for t in results)
        return state["cash"] + h_val

    total_val = calc_total_value()
    for t, r in results.items():
        qty_held = state["holdings"].get(t, 0)
        if qty_held <= 0:
            continue
        cur_p = r["price"]
        cur_w = (qty_held * cur_p) / total_val if total_val > 0 else 0.0
        diff = target_weights[t] - cur_w

        if r["signal"] == "BEARISH" or diff < -REBALANCE_BAND:
            sell_qty = qty_held if r["signal"] == "BEARISH" else min(qty_held, int((abs(diff) * total_val) // cur_p))
            if sell_qty > 0:
                state["cash"] += sell_qty * cur_p * (1.0 - COST_RATE)
                state["holdings"][t] = qty_held - sell_qty
                if state["holdings"][t] == 0:
                    state["avg_buy"][t] = 0.0
                    state["peak_price"].pop(t, None)
                state["trades"].append({
                    "Time": NOW_IST, "Action": "AUTO SELL",
                    "Asset": t, "Qty": sell_qty, "Price (₹)": round(cur_p, 2)
                })
                print(f"  -> AUTO SELL: {sell_qty} {t} @ ₹{cur_p:.2f}")

    # 4. Execute BUYS for underweight / bullish stocks
    total_val = calc_total_value()
    for t, r in results.items():
        cur_p = r["price"]
        qty_held = state["holdings"].get(t, 0)
        cur_w = (qty_held * cur_p) / total_val if total_val > 0 else 0.0
        diff = target_weights[t] - cur_w

        if diff > REBALANCE_BAND and target_weights[t] > 0:
            spend = diff * total_val
            buy_qty = int(spend // (cur_p * (1.0 + COST_RATE)))
            total_cost = buy_qty * cur_p * (1.0 + COST_RATE)
            # Keep minimum cash floor protected
            if buy_qty > 0 and (state["cash"] - total_cost) >= (total_val * MIN_CASH_BUFFER * 0.9):
                prev_avg = state["avg_buy"].get(t, 0.0)
                state["cash"] -= total_cost
                new_qty = qty_held + buy_qty
                state["holdings"][t] = new_qty
                state["avg_buy"][t] = ((qty_held * prev_avg) + total_cost) / new_qty
                state["peak_price"][t] = max(state["peak_price"].get(t, cur_p), cur_p)
                state["trades"].append({
                    "Time": NOW_IST, "Action": "AUTO BUY",
                    "Asset": t, "Qty": buy_qty, "Price (₹)": round(cur_p, 2)
                })
                print(f"  -> AUTO BUY:  {buy_qty} {t} @ ₹{cur_p:.2f}")

    # 5. Record Daily Valuation & Save portfolio.json
    final_total = calc_total_value()
    pnl = final_total - state["starting_cash"]
    state["last_run"] = NOW_IST
    state["latest_signals"] = {
        t: {"price": r["price"], "signal": r["signal"], "ai_prob": r["ens_prob"], "news": r["news_score"]}
        for t, r in results.items()
    }

    # Update today's equity snapshot (replace if run multiple times today)
    state["equity_history"] = [e for e in state["equity_history"] if e.get("date") != TODAY_STR]
    state["equity_history"].append({
        "date": TODAY_STR,
        "total_value": round(final_total, 2),
        "cash": round(state["cash"], 2),
        "pnl": round(pnl, 2),
    })

    with open(PORTFOLIO_FILE, "w") as f:
        json.dump(state, f, indent=2)

    print(f"\nSaved {PORTFOLIO_FILE} | Total Virtual Value: ₹{final_total:,.2f} (P&L: ₹{pnl:+,.2f})")


if __name__ == "__main__":
    main()
