import io
import json
import os
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ==============================================================================
# 1. APP CONFIG & MODERN FINTECH UI STYLING
# ==============================================================================
GITHUB_REPO = "krishiv2222/Quant-Jane-street-model"
GITHUB_BRANCH = "main"
IST = timezone(timedelta(hours=5, minutes=30))

st.set_page_config(
    page_title="Quant AI Desk",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #0b1120;
        color: #f1f5f9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #0f172a;
        border-right: 1px solid #1e293b;
    }
    h1, h2, h3 {
        color: #f8fafc !important;
        font-weight: 700 !important;
        letter-spacing: -0.3px;
    }
    div[data-testid="stMetric"] {
        background-color: #131c31;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 14px 16px;
    }
    .clean-card {
        background-color: #131c31;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 16px 18px;
        margin-bottom: 12px;
    }
    .live-pill {
        display: inline-block;
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
    }
    .badge-buy { background: rgba(16,185,129,0.16); color: #34d399; padding: 3px 9px; border-radius: 6px; font-weight: 700; font-size: 12px; }
    .badge-sell { background: rgba(244,63,94,0.16); color: #fb7185; padding: 3px 9px; border-radius: 6px; font-weight: 700; font-size: 12px; }
    .badge-neut { background: rgba(245,158,11,0.16); color: #fbbf24; padding: 3px 9px; border-radius: 6px; font-weight: 700; font-size: 12px; }
    .news-card {
        background-color: #131c31;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .news-card a { color: #60a5fa; text-decoration: none; font-weight: 600; font-size: 15px; }
    .news-meta { color: #94a3b8; font-size: 12px; margin-top: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 2. CONSTANTS & SHARED SESSION STATE
# ==============================================================================
FALLBACK_STOCKS = [
    ("NIFTYBEES", "Nippon India ETF Nifty 50 BeES"),
    ("GOLDBEES", "Nippon India ETF Gold BeES"),
    ("BANKBEES", "Nippon India ETF Bank BeES"),
    ("JUNIORBEES", "Nippon India ETF Nifty Next 50 Junior BeES"),
    ("SILVERBEES", "Nippon India Silver ETF"),
    ("RELIANCE", "Reliance Industries Limited"),
    ("TCS", "Tata Consultancy Services Limited"),
    ("HDFCBANK", "HDFC Bank Limited"),
    ("ICICIBANK", "ICICI Bank Limited"),
    ("BHARTIARTL", "Bharti Airtel Limited"),
    ("SBIN", "State Bank of India"),
    ("INFY", "Infosys Limited"),
    ("ITC", "ITC Limited"),
    ("HINDUNILVR", "Hindustan Unilever Limited"),
    ("LT", "Larsen & Toubro Limited"),
    ("BAJFINANCE", "Bajaj Finance Limited"),
    ("HCLTECH", "HCL Technologies Limited"),
    ("MARUTI", "Maruti Suzuki India Limited"),
    ("SUNPHARMA", "Sun Pharmaceutical Industries Limited"),
    ("M&M", "Mahindra & Mahindra Limited"),
    ("KOTAKBANK", "Kotak Mahindra Bank Limited"),
    ("TITAN", "Titan Company Limited"),
    ("AXISBANK", "Axis Bank Limited"),
    ("NTPC", "NTPC Limited"),
    ("TATAMOTORS", "Tata Motors Limited"),
    ("ADANIENT", "Adani Enterprises Limited"),
    ("WIPRO", "Wipro Limited"),
    ("TATASTEEL", "Tata Steel Limited"),
    ("TRENT", "Trent Limited"),
    ("HAL", "Hindustan Aeronautics Limited"),
    ("BEL", "Bharat Electronics Limited"),
    ("DRREDDY", "Dr. Reddy's Laboratories Limited"),
    ("CIPLA", "Cipla Limited"),
    ("ASIANPAINT", "Asian Paints Limited"),
]

DEFAULT_SCREENER = [
    "NIFTYBEES.NS", "GOLDBEES.NS", "BANKBEES.NS", "RELIANCE.NS", "TCS.NS",
    "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS", "SBIN.NS", "BHARTIARTL.NS",
    "ITC.NS", "LT.NS", "BAJFINANCE.NS", "SUNPHARMA.NS", "HAL.NS",
]
MACRO_TICKERS = ["^GSPC", "INR=X", "^INDIAVIX"]

if "sandbox" not in st.session_state:
    st.session_state.sandbox = {
        "starting_cash": 100000.0,
        "cash": 100000.0,
        "holdings": {},
        "avg_buy": {},
        "peak_price": {},
        "trades": [],
    }
if "selected_trade_idx" not in st.session_state:
    st.session_state.selected_trade_idx = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "chart_ticker" not in st.session_state:
    st.session_state.chart_ticker = "NIFTYBEES.NS"


# ==============================================================================
# 3. LIVE GITHUB SYNC & MARKET DATA HELPERS
# ==============================================================================
def fetch_repo_json(filename):
    """Reads latest bot output directly from GitHub raw URL (live sync), falling back to local file."""
    raw_url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_BRANCH}/{filename}?t={int(time.time() // 20)}"
    try:
        r = requests.get(raw_url, timeout=5)
        if r.status_code == 200:
            return r.json(), "GitHub Live"
    except Exception:
        pass
    if os.path.exists(filename):
        try:
            with open(filename, "r") as f:
                return json.load(f), "Local File"
        except Exception:
            pass
    return None, "Not Yet Created"


def flatten_ohlcv(df):
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if "Close" in df.columns:
        df = df.dropna(subset=["Close"])
    return df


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


@st.cache_data(ttl=86400)
def load_nse_stock_list():
    if os.path.exists("EQUITY_L.csv"):
        try:
            df = pd.read_csv("EQUITY_L.csv")
            df.columns = [c.strip().upper() for c in df.columns]
            if "SYMBOL" in df.columns and "NAME OF COMPANY" in df.columns:
                out = df[["SYMBOL", "NAME OF COMPANY"]].dropna().copy()
                out["SYMBOL"] = out["SYMBOL"].astype(str).str.strip()
                out["NAME OF COMPANY"] = out["NAME OF COMPANY"].astype(str).str.strip()
                etf_df = pd.DataFrame(FALLBACK_STOCKS[:5], columns=["SYMBOL", "NAME OF COMPANY"])
                out = pd.concat([etf_df, out], ignore_index=True).drop_duplicates(subset=["SYMBOL"])
                out["TICKER"] = out["SYMBOL"] + ".NS"
                return out, True
        except Exception:
            pass

    url = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
    try:
        resp = requests.get(url, headers=headers, timeout=6)
        resp.raise_for_status()
        df = pd.read_csv(io.BytesIO(resp.content))
        df.columns = [c.strip().upper() for c in df.columns]
        if "SYMBOL" in df.columns and "NAME OF COMPANY" in df.columns:
            out = df[["SYMBOL", "NAME OF COMPANY"]].dropna().copy()
            out["SYMBOL"] = out["SYMBOL"].astype(str).str.strip()
            out["NAME OF COMPANY"] = out["NAME OF COMPANY"].astype(str).str.strip()
            etf_df = pd.DataFrame(FALLBACK_STOCKS[:5], columns=["SYMBOL", "NAME OF COMPANY"])
            out = pd.concat([etf_df, out], ignore_index=True).drop_duplicates(subset=["SYMBOL"])
            out["TICKER"] = out["SYMBOL"] + ".NS"
            return out, True
    except Exception:
        pass
    fb = pd.DataFrame(FALLBACK_STOCKS, columns=["SYMBOL", "NAME OF COMPANY"])
    fb["TICKER"] = fb["SYMBOL"] + ".NS"
    return fb, False


@st.cache_data(ttl=60)
def fetch_latest_prices(tickers):
    if not tickers:
        return {}
    try:
        raw = yf.download(tickers, period="5d", auto_adjust=True, progress=False, threads=False)
        closes = extract_close_df(raw, tickers)
        return {t: float(closes[t].dropna().iloc[-1]) for t in tickers if t in closes.columns and not closes[t].dropna().empty}
    except Exception:
        return {}


@st.cache_data(ttl=300)
def load_ohlcv(ticker, period):
    try:
        raw = yf.download(ticker, period=period, auto_adjust=True, progress=False, threads=False)
        return flatten_ohlcv(raw)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=900)
def load_macro_df():
    try:
        raw = yf.download(MACRO_TICKERS, period="2y", auto_adjust=True, progress=False, threads=False)
        return extract_close_df(raw, MACRO_TICKERS)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600)
def load_fundamentals(ticker):
    try:
        info = yf.Ticker(ticker).info or {}
        return {
            "Sector": info.get("sector") or info.get("category") or "ETF / Index",
            "P/E Ratio": info.get("trailingPE"),
            "Market Cap": info.get("marketCap"),
            "ROE (%)": (info.get("returnOnEquity") * 100) if info.get("returnOnEquity") else None,
            "52W High": info.get("fiftyTwoWeekHigh"),
            "52W Low": info.get("fiftyTwoWeekLow"),
        }
    except Exception:
        return {}


@st.cache_data(ttl=600)
def fetch_daily_news(query, max_items=12):
    analyzer = SentimentIntensityAnalyzer()
    articles, seen = [], set()
    rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        if r.status_code == 200:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:max_items]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()[:22]
                src_el = item.find("source")
                source = src_el.text.strip() if src_el is not None and src_el.text else "Google News"
                if title and title not in seen:
                    seen.add(title)
                    score = analyzer.polarity_scores(title)["compound"]
                    articles.append({"title": title, "link": link, "source": source, "published": pub, "score": score})
    except Exception:
        pass
    avg_score = float(np.mean([a["score"] for a in articles])) if articles else 0.0
    return articles[:max_items], avg_score


# ==============================================================================
# 4. QUANT ML ENGINE (ENSEMBLE + WALK-FORWARD + SCREENER)
# ==============================================================================
def build_features(df, macro):
    df = flatten_ohlcv(df)
    price = df["Close"].astype(float)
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

    if {"High", "Low", "Close"}.issubset(df.columns):
        tr = pd.concat([
            df["High"] - df["Low"],
            (df["High"] - price.shift(1)).abs(),
            (df["Low"] - price.shift(1)).abs(),
        ], axis=1).max(axis=1)
        feat["atr_14"] = tr.rolling(14).mean()
        feat["atr_pct"] = feat["atr_14"] / price
    else:
        feat["atr_14"] = price * feat["vol_20"]
        feat["atr_pct"] = feat["vol_20"]

    if macro is not None and not macro.empty:
        for m in MACRO_TICKERS:
            if m in macro.columns:
                aligned = macro[m].reindex(price.index).ffill()
                feat[f"{m}_lag"] = aligned.shift(1) if m == "^INDIAVIX" else aligned.pct_change(5).shift(1)
    return feat, price


def make_boost_model():
    if HAS_XGB:
        return XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42
        )
    return GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)


def fit_pair(X, y):
    if y.nunique() < 2:
        return None, None
    rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42).fit(X, y)
    gb = make_boost_model().fit(X, y)
    return rf, gb


def prob_of_one(model, X_rows):
    if model is None:
        return np.full(len(X_rows), 0.50)
    classes = list(model.classes_)
    if 1 in classes:
        return model.predict_proba(X_rows)[:, classes.index(1)]
    return np.zeros(len(X_rows))


def detect_regime(row):
    vix = float(row["^INDIAVIX_lag"]) if "^INDIAVIX_lag" in row and pd.notna(row["^INDIAVIX_lag"]) else 15.0
    vol = float(row["vol_20"]) if "vol_20" in row and pd.notna(row["vol_20"]) else 0.01
    ma = float(row["ma_ratio"]) if "ma_ratio" in row and pd.notna(row["ma_ratio"]) else 0.0
    if vix >= 22.0 or vol >= 0.025:
        return "HIGH VOLATILITY"
    if ma >= 0.015:
        return "UPTREND"
    if ma <= -0.015:
        return "DOWNTREND"
    return "SIDEWAYS"


@st.cache_data(ttl=900)
def run_ensemble_quant(ticker, news_score):
    df = load_ohlcv(ticker, "2y")
    if df.empty or len(df) < 90:
        return None
    macro = load_macro_df()
    feat, price = build_features(df, macro)
    fcols = [c for c in feat.columns if c != "atr_14"]
    future_p = price.shift(-5)
    feat["target"] = pd.Series(np.where(future_p.isna(), np.nan, (future_p > price).astype(float)), index=price.index)

    valid_latest = feat.dropna(subset=fcols)
    train = feat.dropna(subset=fcols + ["target"])
    if valid_latest.empty or len(train) < 50:
        return None

    latest_full = valid_latest.iloc[[-1]]
    X, y = train[fcols], train["target"].astype(int)
    split = int(len(X) * 0.80)
    rf_e, gb_e = fit_pair(X.iloc[:split], y.iloc[:split])
    p_test = (prob_of_one(rf_e, X.iloc[split:]) + prob_of_one(gb_e, X.iloc[split:])) / 2.0
    test_acc = float(((p_test >= 0.50).astype(int) == y.iloc[split:].values).mean())

    rf_l, gb_l = fit_pair(X, y)
    rf_p = float(prob_of_one(rf_l, latest_full[fcols])[0])
    gb_p = float(prob_of_one(gb_l, latest_full[fcols])[0])
    ens_p = (rf_p + gb_p) / 2.0
    comp = (0.72 * ens_p) + (0.28 * ((news_score + 1.0) / 2.0))
    regime = detect_regime(latest_full.iloc[0])
    signal = "BULLISH" if comp >= 0.56 and regime != "HIGH VOLATILITY" else ("BEARISH" if comp <= 0.44 else "NEUTRAL")

    return {
        "rf_prob": rf_p, "gb_prob": gb_p, "ens_prob": ens_p,
        "test_acc": test_acc, "rsi": float(latest_full["rsi_14"].iloc[0]),
        "atr_14": float(latest_full["atr_14"].iloc[0]) if pd.notna(latest_full["atr_14"].iloc[0]) else float(price.iloc[-1] * 0.02),
        "regime": regime, "composite": comp, "signal": signal,
    }


@st.cache_data(ttl=900)
def scan_watchlist(watchlist_tickers):
    rows, macro = [], load_macro_df()
    raw = yf.download(watchlist_tickers, period="2y", auto_adjust=True, progress=False, threads=False)
    for t in watchlist_tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                cols = {c: raw[c][t] for c in ["Open", "High", "Low", "Close", "Volume"] if c in raw.columns.get_level_values(0) and t in raw[c].columns}
                sub = flatten_ohlcv(pd.DataFrame(cols))
            else:
                sub = flatten_ohlcv(raw)
            if len(sub) < 90:
                continue
            feat, price = build_features(sub, macro)
            fcols = [c for c in feat.columns if c != "atr_14"]
            future = price.shift(-5)
            feat["target"] = pd.Series(np.where(future.isna(), np.nan, (future > price).astype(float)), index=price.index)
            valid_latest = feat.dropna(subset=fcols)
            train = feat.dropna(subset=fcols + ["target"])
            if valid_latest.empty or len(train) < 50:
                continue
            rf, gb = fit_pair(train[fcols], train["target"].astype(int))
            latest_full = valid_latest.iloc[[-1]]
            prob = float((prob_of_one(rf, latest_full[fcols])[0] + prob_of_one(gb, latest_full[fcols])[0]) / 2.0)
            regime = detect_regime(latest_full.iloc[0])
            sig = "BULLISH" if prob >= 0.56 and regime != "HIGH VOLATILITY" else ("BEARISH" if prob <= 0.44 else "NEUTRAL")
            rows.append({
                "Ticker": t, "Price (₹)": round(float(price.iloc[-1]), 2),
                "5D Chg (%)": round(float(latest_full["ret_5d"].iloc[0]) * 100, 2),
                "RSI(14)": round(float(latest_full["rsi_14"].iloc[0]), 1),
                "Regime": regime, "AI Up Prob (%)": round(prob * 100, 1), "Signal": sig,
            })
        except Exception:
            continue
    out = pd.DataFrame(rows)
    return out.sort_values("AI Up Prob (%)", ascending=False).reset_index(drop=True) if not out.empty else out


@st.cache_data(ttl=900)
def run_walk_forward_backtest(ticker, cost_pct=0.15, entry_thresh=0.52):
    df = load_ohlcv(ticker, "2y")
    if df.empty or len(df) < 180:
        return None
    macro = load_macro_df()
    feat, price = build_features(df, macro)
    fcols = [c for c in feat.columns if c != "atr_14"]
    feat["next_ret"] = price.pct_change().shift(-1)
    future_p = price.shift(-5)
    feat["target"] = pd.Series(np.where(future_p.isna(), np.nan, (future_p > price).astype(float)), index=price.index)
    data = feat.dropna(subset=fcols + ["next_ret", "target"]).copy()
    if len(data) < 120:
        return None

    start_idx = int(len(data) * 0.55)
    positions, rf_m, gb_m = [], None, None
    for i in range(start_idx, len(data)):
        if rf_m is None or (i - start_idx) % 20 == 0:
            t_end = max(30, i - 5)
            rf_m, gb_m = fit_pair(data[fcols].iloc[:t_end], data["target"].iloc[:t_end].astype(int))
        X_cur = data[fcols].iloc[[i]]
        p = float((prob_of_one(rf_m, X_cur)[0] + prob_of_one(gb_m, X_cur)[0]) / 2.0)
        positions.append(1 if p >= entry_thresh else 0)

    bt = pd.DataFrame(index=data.index[start_idx:])
    bt["pos"] = positions
    bt["bh_ret"] = data["next_ret"].iloc[start_idx:].values
    bt["trade_change"] = bt["pos"].diff().abs().fillna(bt["pos"].iloc[0])
    bt["strat_ret"] = (bt["pos"] * bt["bh_ret"]) - (bt["trade_change"] * (cost_pct / 100.0))
    bt["Strategy (₹1L)"] = 100000.0 * (1.0 + bt["strat_ret"]).cumprod()
    bt["Buy & Hold (₹1L)"] = 100000.0 * (1.0 + bt["bh_ret"]).cumprod()

    def calc_metrics(r, eq):
        tot = (eq.iloc[-1] / 100000.0 - 1.0) * 100
        std = r.std()
        sharpe = (r.mean() / std) * np.sqrt(252) if std and std > 0 else 0.0
        dd = ((eq / eq.cummax()) - 1.0).min() * 100
        act = r[r != 0]
        wr = (act > 0).mean() * 100 if len(act) > 0 else 0.0
        g, l = act[act > 0].sum(), abs(act[act < 0].sum())
        pf = (g / l) if l > 0 else (2.0 if g > 0 else 0.0)
        return {"Return (%)": tot, "Sharpe": sharpe, "Max DD (%)": dd, "Win Rate (%)": wr, "Profit Factor": pf}

    return bt, calc_metrics(bt["strat_ret"], bt["Strategy (₹1L)"]), calc_metrics(bt["bh_ret"], bt["Buy & Hold (₹1L)"]), int(bt["trade_change"].sum())


# ==============================================================================
# 5. INTERACTIVE TRADE EXPLAINER ("ASK WHY & HOW" ENGINE)
# ==============================================================================
def answer_trade_question(question, selected_trade, portfolio, plan):
    q = question.lower().strip()
    trades = (portfolio or {}).get("trades", [])
    picks = (plan or {}).get("picks", {})
    holdings = (portfolio or {}).get("holdings", {})

    # Identify target trade (check if user typed a ticker name, else use selected_trade)
    target_trade = selected_trade
    for tr in reversed(trades):
        sym_clean = tr.get("Asset", "").replace(".NS", "").lower()
        if sym_clean and sym_clean in q:
            target_trade = tr
            break
    if target_trade is None and trades:
        target_trade = trades[-1]

    # Case 1: Portfolio-wide / strategy questions
    if any(w in q for w in ["plan", "today", "strategy", "pick", "choose", "all stocks"]) and not target_trade:
        if not picks:
            return "Today's morning scan hasn't generated `daily_plan.json` yet. Trigger **Run workflow** in GitHub Actions and I'll have today's Top 10 AI picks ready."
        top3 = sorted(picks.items(), key=lambda x: x[1].get("composite", 0), reverse=True)[:3]
        lines = [f"- **{t}**: Composite **{v['composite']}/100** (ML Up Odds {v['ai_prob']}%, News {v['news']:+.2f}, Bias: `{v['bias']}`)" for t, v in top3]
        return (
            f"### How Today's Strategy Works\n"
            f"1. **Morning Funnel:** I scanned liquid NSE equities using momentum, 10/30 trend, and volume surge, then ran **Random Forest + XGBoost + News Sentiment** on the top {len(picks)} stocks.\n"
            f"2. **Top Ranked Picks Today ({plan.get('date', 'Latest')}):**\n" + "\n".join(lines) + "\n"
            f"3. **Intraday Execution:** Every 30 minutes I check 15-minute **VWAP**, **EMA 9/21**, and **RSI** so I only buy into strength and exit automatically on ATR stops or targets."
        )

    if target_trade is None:
        return (
            "No automated paper trades have been executed yet! Here is why:\n"
            "- Either the GitHub Actions workflow hasn't run yet, **or** none of today's shortlisted stocks met all 3 strict entry rules (`Bias == BULLISH`, `Price > Intraday VWAP`, and `EMA 9 > EMA 21` with `RSI < 72`).\n"
            "- Go to your GitHub **Actions** tab and tap **Run workflow** to trigger a fresh scan."
        )

    asset = target_trade.get("Asset", "Unknown")
    action = target_trade.get("Action", "TRADE")
    qty = target_trade.get("Qty", 0)
    price = float(target_trade.get("Price (₹)", target_trade.get("Price", 0.0)))
    t_time = target_trade.get("Time", "N/A")
    reason = target_trade.get("Reason", "Rule-based quant signal")
    trade_val = qty * price

    p_info = picks.get(asset, {})
    ai_prob = p_info.get("ai_prob")
    news_sc = p_info.get("news")
    comp_sc = p_info.get("composite")
    atr_v = p_info.get("daily_atr")

    stop_p = (portfolio or {}).get("stop_price", {}).get(asset)
    target_p = (portfolio or {}).get("target_price", {}).get(asset)
    avg_p = (portfolio or {}).get("avg_buy", {}).get(asset, price)
    still_held = holdings.get(asset, 0) > 0

    # Build targeted or full answer
    wants_sizing = any(w in q for w in ["how much", "quantity", "qty", "shares", "size", "math", "calculate"])
    wants_exit = any(w in q for w in ["exit", "sell", "stop", "target", "profit", "when will"])
    wants_why = any(w in q for w in ["why", "how", "explain", "reason", "signal", "execute"]) or (not wants_sizing and not wants_exit)

    parts = [f"### Trade Breakdown: `{action}` {qty} × **{asset}** @ ₹{price:,.2f} *(₹{trade_val:,.0f})*\n*Executed: {t_time}*"]

    if wants_why:
        why_block = f"**1. Why I executed this trade:**\n- **Recorded Trigger:** `{reason}`\n"
        if "BUY" in action.upper():
            if comp_sc is not None:
                why_block += (
                    f"- **AI & Data Conviction:** Combined Quant Score was **{comp_sc}/100** "
                    f"(Ensemble ML 5-day up probability: **{ai_prob}%**, News Sentiment: **{news_sc:+.2f}**).\n"
                )
            why_block += (
                "- **Intraday Timing Gate:** On the 15-minute chart, price was trading **above VWAP** with **EMA 9 > EMA 21** and **RSI < 72**, confirming institutional buying momentum without chasing an overbought spike.\n"
            )
        else:
            why_block += (
                "- **Automated Risk/Exit Engine:** The exit rule triggered automatically to either lock in profit or protect capital before a deeper drawdown, deducting a simulated **0.15%** fee + slippage.\n"
            )
        parts.append(why_block)

    if wants_sizing or wants_why:
        eq = float((portfolio or {}).get("cash", 0.0)) + sum(
            holdings.get(k, 0) * float((portfolio or {}).get("avg_buy", {}).get(k, 0.0)) for k in holdings if holdings.get(k, 0) > 0
        )
        atr_note = f"14-day ATR of **₹{atr_v:.2f}**" if atr_v else "estimated daily volatility (ATR)"
        parts.append(
            f"**2. How I calculated the exact size ({qty} shares):**\n"
            f"- **Volatility Risk Formula:** Risk only **1.5%** of portfolio equity per trade divided by `2.0 × ATR` ({atr_note}). Volatile stocks automatically get fewer shares.\n"
            f"- **Hard Safety Caps:** Never exceed **22%** of total equity in one stock, max **5** open positions at once, and always keep at least **10%** cash untouched.\n"
            f"- **Simulated Costs:** Every order includes **0.15%** virtual brokerage + STT + slippage."
        )

    if wants_exit or wants_why:
        if still_held:
            stop_txt = f"₹{stop_p:,.2f}" if stop_p else f"~₹{avg_p * 0.92:,.2f} (8% trail)"
            targ_txt = f"₹{target_p:,.2f}" if target_p else f"~₹{avg_p * 1.12:,.2f}"
            parts.append(
                f"**3. My Active Exit Plan for {asset}:**\n"
                f"- **Trailing Stop-Loss:** Exits automatically if price drops to **{stop_txt}** (moves upward as the stock makes new highs).\n"
                f"- **Take-Profit Target:** Books profit automatically at **{targ_txt}** (`+3.5 × ATR`, giving a **1.75 : 1** reward-to-risk ratio).\n"
                f"- **Momentum Exit:** Also locks gains early if price breaks below intraday VWAP + EMA 9 crosses under EMA 21 while in profit, or if the daily AI flips `BEARISH`."
            )
        else:
            parts.append(f"**3. Position Status:** `{asset}` is currently **closed** (0 shares held).")

    return "\n\n".join(parts)


# ==============================================================================
# 6. CHART BUILDER
# ==============================================================================
def build_clean_chart(df, ticker, chart_type, overlays, show_volume, show_rsi):
    df = df.dropna(subset=[c for c in ["Open", "High", "Low", "Close"] if c in df.columns]).copy()
    sub_panels = []
    if show_volume and "Volume" in df.columns:
        sub_panels.append("Volume")
    if show_rsi:
        sub_panels.append("RSI (14)")

    rows = 1 + len(sub_panels)
    heights = [1.0] if rows == 1 else ([0.74, 0.26] if rows == 2 else [0.60, 0.20, 0.20])
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=heights)

    if chart_type == "Candlestick":
        fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name=ticker, increasing_line_color="#10b981", decreasing_line_color="#f43f5e"), row=1, col=1)
    elif chart_type == "Heikin-Ashi":
        ha_c = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0
        ha_o = np.zeros(len(df))
        ha_o[0] = (df["Open"].iloc[0] + df["Close"].iloc[0]) / 2.0
        for i in range(1, len(df)):
            ha_o[i] = (ha_o[i - 1] + ha_c.iloc[i - 1]) / 2.0
        ha_os = pd.Series(ha_o, index=df.index)
        fig.add_trace(go.Candlestick(x=df.index, open=ha_os, high=pd.concat([df["High"], ha_os, ha_c], axis=1).max(axis=1), low=pd.concat([df["Low"], ha_os, ha_c], axis=1).min(axis=1), close=ha_c, name="Heikin-Ashi", increasing_line_color="#38bdf8", decreasing_line_color="#fb7185"), row=1, col=1)
    elif chart_type == "OHLC Bars":
        fig.add_trace(go.Ohlc(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name=ticker, increasing_line_color="#10b981", decreasing_line_color="#f43f5e"), row=1, col=1)
    elif chart_type == "Area":
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"], mode="lines", name=ticker, line=dict(color="#38bdf8", width=2.2), fill="tozeroy", fillcolor="rgba(56,189,248,0.14)"), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"], mode="lines", name=ticker, line=dict(color="#38bdf8", width=2.4)), row=1, col=1)

    if "SMA 20" in overlays:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(20).mean(), name="SMA 20", line=dict(color="#fbbf24", width=1.4)), row=1, col=1)
    if "SMA 50" in overlays:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(50).mean(), name="SMA 50", line=dict(color="#a78bfa", width=1.4)), row=1, col=1)
    if "Bollinger Bands" in overlays:
        mid, std = df["Close"].rolling(20).mean(), df["Close"].rolling(20).std()
        fig.add_trace(go.Scatter(x=df.index, y=mid + 2 * std, name="BB Upper", line=dict(color="#64748b", width=1, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=mid - 2 * std, name="BB Lower", line=dict(color="#64748b", width=1, dash="dash"), fill="tonexty", fillcolor="rgba(100,116,139,0.10)"), row=1, col=1)

    r_idx = 2
    if "Volume" in sub_panels:
        cols = np.where(df["Close"] >= df["Open"], "rgba(16,185,129,0.45)", "rgba(244,63,94,0.45)")
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=cols), row=r_idx, col=1)
        r_idx += 1
    if "RSI (14)" in sub_panels:
        d = df["Close"].diff()
        rsi = 100 - (100 / (1 + (d.clip(lower=0).rolling(14).mean() / (-d.clip(upper=0)).rolling(14).mean().replace(0, np.nan))))
        fig.add_trace(go.Scatter(x=df.index, y=rsi, name="RSI 14", line=dict(color="#38bdf8", width=1.6)), row=r_idx, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="#f43f5e", row=r_idx, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#10b981", row=r_idx, col=1)

    fig.update_layout(
        height=440 + (130 * len(sub_panels)),
        paper_bgcolor="#0b1120", plot_bgcolor="#0f172a",
        font=dict(color="#e2e8f0", size=12),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=30, b=10),
    )
    fig.update_xaxes(gridcolor="#1e293b")
    fig.update_yaxes(gridcolor="#1e293b")
    return fig


def render_news_cards(articles):
    if not articles:
        st.info("No headlines available right now.")
        return
    for art in articles:
        if art["score"] >= 0.15:
            badge = f'<span class="badge-buy">BULLISH ({art["score"]:+.2f})</span>'
        elif art["score"] <= -0.15:
            badge = f'<span class="badge-sell">BEARISH ({art["score"]:+.2f})</span>'
        else:
            badge = f'<span class="badge-neut">NEUTRAL ({art["score"]:+.2f})</span>'
        st.markdown(
            f'<div class="news-card"><a href="{art["link"]}" target="_blank">{art["title"]}</a>'
            f'<div class="news-meta">{badge} &nbsp;•&nbsp; {art["source"]} &nbsp;•&nbsp; {art["published"]}</div></div>',
            unsafe_allow_html=True,
        )


# ==============================================================================
# 7. DEDICATED PAGES (ONE CLEAN PAGE PER FEATURE)
# ==============================================================================
def page_live_trades():
    h1, h2 = st.columns([3, 1])
    with h1:
        st.title("🔴 Live AI Trades")
        st.caption("Real-time monitor synced with your autonomous GitHub Actions paper-trading bot.")
    with h2:
        st.write("")
        live_on = st.toggle("Auto-Refresh (30s)", value=True)

    run_interval = 30 if live_on else None

    @st.fragment(run_every=run_interval)
    def render_live_stream():
        portfolio, p_src = fetch_repo_json("portfolio.json")
        now_str = datetime.now(IST).strftime("%I:%M:%S %p IST")

        if not portfolio:
            st.info(
                "**Waiting for your bot's first automated run.**\n\n"
                "Open your GitHub repository → **Actions** → **Run workflow** to generate `portfolio.json`. "
                "This screen will automatically light up with live trades as soon as it finishes!"
            )
            return

        last_run = portfolio.get("last_run", "Unknown")
        st.markdown(
            f'<span class="live-pill">● LIVE SYNCED ({p_src})</span> &nbsp; '
            f'<span style="color:#94a3b8;font-size:13px;">Screen checked: {now_str} &nbsp;|&nbsp; Bot last traded: {last_run}</span>',
            unsafe_allow_html=True,
        )
        st.write("")

        holdings = portfolio.get("holdings", {})
        held_tickers = [t for t, q in holdings.items() if q > 0]
        live_prices = fetch_latest_prices(held_tickers)

        holdings_val = 0.0
        for t in held_tickers:
            p = live_prices.get(t, portfolio.get("avg_buy", {}).get(t, 0.0))
            holdings_val += holdings[t] * p

        cash = float(portfolio.get("cash", 0.0))
        start_cash = float(portfolio.get("starting_cash", 100000.0))
        total_eq = cash + holdings_val
        pnl = total_eq - start_cash
        pnl_pct = (pnl / start_cash) * 100 if start_cash else 0.0
        trades = portfolio.get("trades", [])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Virtual Portfolio Value", f"₹{total_eq:,.2f}", f"₹{pnl:+,.2f} ({pnl_pct:+.2f}%)")
        c2.metric("Available Virtual Cash", f"₹{cash:,.2f}")
        c3.metric("Active AI Positions", f"{len(held_tickers)} / 5")
        c4.metric("Total AI Trades", len(trades))

        # Equity Curve from Bot History
        eq_hist = portfolio.get("equity_history", [])
        if len(eq_hist) >= 2:
            eq_df = pd.DataFrame(eq_hist)
            fig = go.Figure(go.Scatter(
                x=eq_df["date"], y=eq_df["total_value"], mode="lines+markers",
                line=dict(color="#10b981", width=2.5), fill="tozeroy", fillcolor="rgba(16,185,129,0.12)"
            ))
            fig.update_layout(
                height=240, title="Virtual Portfolio Growth", paper_bgcolor="#0b1120",
                plot_bgcolor="#0f172a", font=dict(color="#e2e8f0"), margin=dict(l=10, r=10, t=35, b=10)
            )
            st.plotly_chart(fig, width="stretch")

        # Open Positions Cards
        st.subheader("Active AI Positions")
        if not held_tickers:
            st.info("No open positions right now—the AI is currently holding 100% virtual cash waiting for clean bullish setups.")
        else:
            for t in held_tickers:
                qty = holdings[t]
                avg_p = float(portfolio.get("avg_buy", {}).get(t, 0.0))
                cur_p = live_prices.get(t, avg_p)
                stop_p = portfolio.get("stop_price", {}).get(t)
                targ_p = portfolio.get("target_price", {}).get(t)
                pos_pnl = (cur_p - avg_p) * qty
                pos_ret = ((cur_p - avg_p) / avg_p) * 100 if avg_p > 0 else 0.0
                color = "#34d399" if pos_pnl >= 0 else "#fb7185"

                with st.container(border=True):
                    a1, a2, a3, a4 = st.columns([2, 2, 2, 1.3])
                    a1.markdown(f"**{t}**  \n`{qty} shares` @ Avg ₹{avg_p:,.2f}")
                    a2.markdown(f"Live: **₹{cur_p:,.2f}**  \n<span style='color:{color};font-weight:700;'>₹{pos_pnl:+,.2f} ({pos_ret:+.2f}%)</span>", unsafe_allow_html=True)
                    a3.markdown(
                        f"Stop-Loss: **₹{stop_p:,.2f}**  \nTarget: **₹{targ_p:,.2f}**" if stop_p and targ_p
                        else "Trailing Stop Active"
                    )
                    if a4.button("Ask Why →", key=f"ask_pos_{t}", width="stretch"):
                        # Find latest trade for this asset
                        match_idx = next((idx for idx in range(len(trades) - 1, -1, -1) if trades[idx].get("Asset") == t), None)
                        st.session_state.selected_trade_idx = match_idx
                        st.switch_page(NAV_ASK_AI)

        # Recent Executed Trades Feed
        st.subheader("Recent AI Trade Feed")
        if not trades:
            st.caption("No executed trades logged yet.")
        else:
            for rev_i, tr in enumerate(reversed(trades[-15:])):
                orig_idx = len(trades) - 1 - rev_i
                act = tr.get("Action", "TRADE")
                badge_cls = "badge-buy" if "BUY" in act.upper() else "badge-sell"
                price_val = float(tr.get("Price (₹)", tr.get("Price", 0.0)))
                reason_txt = tr.get("Reason", "Autonomous quant signal")

                with st.container(border=True):
                    t1, t2, t3 = st.columns([2.2, 4.3, 1.3])
                    t1.markdown(
                        f'<span class="{badge_cls}">{act}</span> &nbsp; **{tr.get("Asset")}**  \n'
                        f'<span style="color:#94a3b8;font-size:12px;">{tr.get("Time", "")}</span>',
                        unsafe_allow_html=True,
                    )
                    t2.markdown(
                        f"**{tr.get('Qty')} shares** @ **₹{price_val:,.2f}**  \n"
                        f"<span style='color:#94a3b8;font-size:13px;'>{reason_txt}</span>",
                        unsafe_allow_html=True,
                    )
                    if t3.button("Ask AI →", key=f"ask_tr_{orig_idx}", width="stretch"):
                        st.session_state.selected_trade_idx = orig_idx
                        st.switch_page(NAV_ASK_AI)

    render_live_stream()


def page_ask_ai():
    st.title("💬 Ask the AI: Why & How?")
    st.caption("Select any executed trade and ask why the AI entered/exited, how it sized the order, or what its exit plan is.")

    portfolio, _ = fetch_repo_json("portfolio.json")
    plan, _ = fetch_repo_json("daily_plan.json")
    trades = (portfolio or {}).get("trades", [])

    selected_trade = None
    if trades:
        options = [
            f"#{i+1} — {tr.get('Action')} {tr.get('Qty')} {tr.get('Asset')} @ ₹{tr.get('Price (₹)', tr.get('Price', 0))} ({tr.get('Time', '')})"
            for i, tr in enumerate(trades)
        ]
        default_idx = st.session_state.selected_trade_idx
        if default_idx is None or default_idx >= len(options):
            default_idx = len(options) - 1
        chosen_label = st.selectbox("Pick a trade to inspect:", options=options, index=default_idx)
        chosen_idx = options.index(chosen_label)
        st.session_state.selected_trade_idx = chosen_idx
        selected_trade = trades[chosen_idx]
    else:
        st.info("No automated trades logged yet—you can still ask about today's AI strategy below!")

    # Quick One-Tap Question Buttons (iPad-friendly)
    st.write("**Quick Questions:**")
    q1, q2, q3, q4 = st.columns(4)
    quick_prompt = None
    if q1.button("Why did you make this trade?", width="stretch"):
        quick_prompt = "Why did you execute this trade?"
    if q2.button("How did you calculate qty?", width="stretch"):
        quick_prompt = "How did you calculate how many shares to buy?"
    if q3.button("When will you exit?", width="stretch"):
        quick_prompt = "When will you exit or take profit on this stock?"
    if q4.button("Explain today's strategy", width="stretch"):
        quick_prompt = "Explain today's strategy and top stock picks."

    # Display Chat Conversation
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_q = st.chat_input("Ask anything about your AI trades (e.g., 'Why did you buy RELIANCE?')")
    final_q = quick_prompt or user_q

    if final_q:
        st.session_state.chat_history.append({"role": "user", "content": final_q})
        reply = answer_trade_question(final_q, selected_trade, portfolio, plan)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.rerun()

    if st.session_state.chat_history:
        if st.button("Clear Chat"):
            st.session_state.chat_history = []
            st.rerun()


def page_daily_plan():
    st.title("🧠 Today's AI Strategy Plan")
    st.caption("Top stocks automatically selected by the morning NSE universe scan for intraday trading.")

    plan, src = fetch_repo_json("daily_plan.json")
    if not plan or not plan.get("picks"):
        st.info("No morning plan found yet (`daily_plan.json`). Trigger **Run workflow** in GitHub Actions to run today's NSE scan.")
        return

    st.success(f"Plan Date: **{plan.get('date')}** | Generated: **{plan.get('created_at')}** ({src})")
    rows = []
    for t, info in plan["picks"].items():
        rows.append({
            "Stock": t,
            "Bias": info.get("bias", "NEUTRAL"),
            "Quant Score (/100)": info.get("composite", 50.0),
            "ML Up Odds (%)": info.get("ai_prob", 50.0),
            "News Sentiment": info.get("news", 0.0),
            "14D ATR (₹)": info.get("daily_atr", 0.0),
        })
    df_plan = pd.DataFrame(rows).sort_values("Quant Score (/100)", ascending=False)
    st.dataframe(df_plan, width="stretch", hide_index=True)

    st.markdown(
        """
        <div class="clean-card">
        <b>How the bot uses this plan during the rest of the day:</b><br>
        • Only <b>BULLISH</b> stocks above are eligible for automated buying.<br>
        • Every 30 minutes, the bot checks 15-minute intraday candles and only buys when <b>Price &gt; VWAP</b>, <b>EMA 9 &gt; EMA 21</b>, and <b>RSI &lt; 72</b>.<br>
        • Exits trigger automatically at <b>-2.0 × ATR trailing stop</b> or <b>+3.5 × ATR take-profit target</b>.
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_charts():
    st.title("📈 Stock Charts & AI Forecast")
    nse_df, _ = load_nse_stock_list()
    nse_df["DISPLAY"] = nse_df["SYMBOL"] + " — " + nse_df["NAME OF COMPANY"]

    c_sel1, c_sel2, c_sel3, c_sel4 = st.columns([3, 2, 1.5, 1.5])
    default_idx = 0
    if st.session_state.chart_ticker in nse_df["TICKER"].values:
        default_idx = int(nse_df.index[nse_df["TICKER"] == st.session_state.chart_ticker][0])
    chosen = c_sel1.selectbox("Search NSE Stock", nse_df["DISPLAY"].tolist(), index=default_idx)
    active_row = nse_df[nse_df["DISPLAY"] == chosen].iloc[0]
    ticker = active_row["TICKER"]
    company = active_row["NAME OF COMPANY"]

    custom = c_sel2.text_input("Or Type Ticker (e.g. NVDA, ZOMATO.NS)").strip().upper()
    if custom:
        ticker, company = custom, custom
    st.session_state.chart_ticker = ticker

    chart_type = c_sel3.selectbox("Graph Style", ["Candlestick", "Heikin-Ashi", "Line", "Area", "OHLC Bars"])
    timeframe = c_sel4.selectbox("Timeframe", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)

    o1, o2, o3 = st.columns([3, 1, 1])
    overlays = o1.multiselect("Overlays", ["SMA 20", "SMA 50", "Bollinger Bands"], default=["SMA 20", "SMA 50"])
    show_vol = o2.checkbox("Volume", value=True)
    show_rsi = o3.checkbox("RSI (14)", value=True)

    ohlcv = load_ohlcv(ticker, timeframe)
    if ohlcv.empty:
        st.error(f"Could not load price data for `{ticker}`.")
        return

    _, news_sc = fetch_daily_news(f"{company} stock India", max_items=6)
    quant = run_ensemble_quant(ticker, news_sc)

    last_p = float(ohlcv["Close"].iloc[-1])
    prev_p = float(ohlcv["Close"].iloc[-2]) if len(ohlcv) >= 2 else last_p
    chg = ((last_p - prev_p) / prev_p) * 100 if prev_p else 0.0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(ticker, f"₹{last_p:,.2f}", f"{chg:+.2f}%")
    if quant:
        m2.metric("AI Signal", quant["signal"], f"Score: {quant['composite']*100:.1f}/100")
        m3.metric("5-Day Up Odds", f"{quant['ens_prob']*100:.1f}%", f"Test Acc: {quant['test_acc']*100:.1f}%")
        m4.metric("Market Regime", quant["regime"], f"RSI: {quant['rsi']:.1f}")

    st.plotly_chart(build_clean_chart(ohlcv, ticker, chart_type, overlays, show_vol, show_rsi), width="stretch")

    with st.expander("🏛️ Company Fundamentals"):
        fund = load_fundamentals(ticker)
        if fund:
            mcap = fund.get("Market Cap")
            st.dataframe(pd.DataFrame([
                {"Metric": "Sector", "Value": str(fund.get("Sector", "N/A"))},
                {"Metric": "Market Cap", "Value": f"₹{mcap/1e7:,.0f} Cr" if mcap else "N/A"},
                {"Metric": "P/E Ratio", "Value": f"{fund['P/E Ratio']:.2f}" if fund.get("P/E Ratio") else "N/A"},
                {"Metric": "ROE", "Value": f"{fund['ROE (%)']:.1f}%" if fund.get("ROE (%)") else "N/A"},
                {"Metric": "52W High / Low", "Value": f"₹{fund.get('52W High') or 0:,.2f} / ₹{fund.get('52W Low') or 0:,.2f}"},
            ]), width="stretch", hide_index=True)


def page_screener():
    st.title("🔍 AI Watchlist Screener")
    st.caption("Rank multiple NSE stocks on demand using the Ensemble AI (Random Forest + XGBoost) and Regime Detector.")
    nse_df, _ = load_nse_stock_list()
    wl = st.multiselect("Choose Stocks to Scan", options=nse_df["TICKER"].tolist(), default=[t for t in DEFAULT_SCREENER if t in nse_df["TICKER"].tolist()])
    if st.button("⚡ Run AI Screener", type="primary"):
        if not wl:
            st.warning("Pick at least one stock.")
        else:
            with st.spinner(f"Scanning {len(wl)} stocks..."):
                df_scan = scan_watchlist(wl)
            if not df_scan.empty:
                st.dataframe(df_scan, width="stretch", hide_index=True)
            else:
                st.warning("No results returned. Try again shortly.")


def page_backtest():
    st.title("🧪 Walk-Forward Backtest & Scorecard")
    st.caption("Tests the Ensemble AI out-of-sample with realistic Indian trading costs against Buy & Hold.")
    nse_df, _ = load_nse_stock_list()
    b1, b2, b3 = st.columns(3)
    ticker = b1.selectbox("Stock to Test", nse_df["TICKER"].tolist(), index=0)
    cost_pct = b2.slider("Fee + Slippage (%)", 0.0, 0.50, 0.15, 0.05)
    thresh = b3.slider("AI Buy Threshold", 0.45, 0.65, 0.52, 0.01)

    if st.button("▶️ Run Backtest", type="primary"):
        with st.spinner("Running walk-forward simulation..."):
            res = run_walk_forward_backtest(ticker, cost_pct=cost_pct, entry_thresh=thresh)
        if res is None:
            st.warning("Not enough 2-year history for this ticker.")
        else:
            bt, s_m, b_m, switches = res
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("AI Return", f"{s_m['Return (%)']:+.2f}%", f"B&H: {b_m['Return (%)']:+.2f}%")
            k2.metric("Sharpe Ratio", f"{s_m['Sharpe']:.2f}", f"B&H: {b_m['Sharpe']:.2f}")
            k3.metric("Max Drawdown", f"{s_m['Max DD (%)']:.2f}%", f"B&H: {b_m['Max DD (%)']:.2f}%")
            k4.metric("Win Rate / PF", f"{s_m['Win Rate (%)']:.1f}%", f"PF: {s_m['Profit Factor']:.2f} ({switches} trades)")

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=bt.index, y=bt["Strategy (₹1L)"], name="Ensemble AI (Net)", line=dict(color="#10b981", width=2.4)))
            fig.add_trace(go.Scatter(x=bt.index, y=bt["Buy & Hold (₹1L)"], name="Buy & Hold", line=dict(color="#94a3b8", width=1.8, dash="dot")))
            fig.update_layout(height=380, paper_bgcolor="#0b1120", plot_bgcolor="#0f172a", font=dict(color="#e2e8f0"), yaxis_title="Virtual ₹", margin=dict(l=10, r=10, t=25, b=10))
            st.plotly_chart(fig, width="stretch")


def page_manual_sandbox():
    st.title("💼 Manual Paper Sandbox")
    st.caption("Practice manual virtual orders and check portfolio correlation without touching your autonomous bot's live account.")
    sb = st.session_state.sandbox
    nse_df, _ = load_nse_stock_list()

    c1, c2, c3, c4 = st.columns([2.5, 1.5, 1, 1])
    ticker = c1.selectbox("Stock", nse_df["TICKER"].tolist(), index=0)
    prices = fetch_latest_prices([ticker])
    live_p = prices.get(ticker, 0.0)
    qty = c2.number_input(f"Qty (₹{live_p:,.2f}/sh)", min_value=1, value=5, step=1)
    with c3:
        st.write(""); st.write("")
        if st.button("🟢 Buy", type="primary", width="stretch") and live_p > 0:
            cost = qty * live_p
            if sb["cash"] >= cost:
                pq, pa = sb["holdings"].get(ticker, 0), sb["avg_buy"].get(ticker, 0.0)
                sb["cash"] -= cost
                sb["holdings"][ticker] = pq + qty
                sb["avg_buy"][ticker] = ((pq * pa) + cost) / (pq + qty)
                sb["trades"].append({"Time": datetime.now(IST).strftime("%Y-%m-%d %H:%M"), "Action": "BUY", "Asset": ticker, "Qty": qty, "Price (₹)": round(live_p, 2)})
                st.success(f"Bought {qty} {ticker}")
            else:
                st.warning("Not enough virtual cash.")
    with c4:
        st.write(""); st.write("")
        if st.button("🔴 Sell", width="stretch") and live_p > 0:
            owned = sb["holdings"].get(ticker, 0)
            if owned >= qty:
                sb["cash"] += qty * live_p
                sb["holdings"][ticker] = owned - qty
                sb["trades"].append({"Time": datetime.now(IST).strftime("%Y-%m-%d %H:%M"), "Action": "SELL", "Asset": ticker, "Qty": qty, "Price (₹)": round(live_p, 2)})
                st.success(f"Sold {qty} {ticker}")
            else:
                st.warning(f"You hold {owned} shares.")

    held = [t for t, q in sb["holdings"].items() if q > 0]
    h_prices = fetch_latest_prices(held)
    h_val = sum(sb["holdings"][t] * h_prices.get(t, sb["avg_buy"].get(t, 0.0)) for t in held)
    tot = sb["cash"] + h_val
    m1, m2, m3 = st.columns(3)
    m1.metric("Sandbox Value", f"₹{tot:,.2f}", f"₹{tot - sb['starting_cash']:+,.2f}")
    m2.metric("Sandbox Cash", f"₹{sb['cash']:,.2f}")
    m3.metric("Open Positions", len(held))

    if sb["trades"]:
        st.dataframe(pd.DataFrame(sb["trades"]), width="stretch", hide_index=True)

    st.subheader("🔥 Correlation Heatmap")
    hm = st.multiselect("Compare 1Y Return Correlations", nse_df["TICKER"].tolist(), default=["NIFTYBEES.NS", "GOLDBEES.NS", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"])
    if len(hm) >= 2:
        raw = yf.download(hm, period="1y", auto_adjust=True, progress=False, threads=False)
        cl = extract_close_df(raw, hm).dropna()
        if not cl.empty and cl.shape[1] >= 2:
            cm = cl.pct_change().dropna().corr().round(2)
            fig = go.Figure(go.Heatmap(z=cm.values, x=cm.columns, y=cm.index, colorscale="RdBu_r", zmin=-1, zmax=1, text=cm.values, texttemplate="%{text}"))
            fig.update_layout(height=340, paper_bgcolor="#0b1120", plot_bgcolor="#0f172a", font=dict(color="#e2e8f0"), margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fig, width="stretch")


def page_news():
    st.title("📰 Daily Market News")
    topic = st.segmented_control("Feed", ["India Markets", "Global & Macro", "Active Stock"], default="India Markets")
    if topic == "Global & Macro":
        arts, sc = fetch_daily_news("global stock market Federal Reserve RBI inflation gold", max_items=15)
    elif topic == "Active Stock":
        arts, sc = fetch_daily_news(f"{st.session_state.chart_ticker.replace('.NS', '')} stock India", max_items=15)
    else:
        arts, sc = fetch_daily_news("Indian stock market Nifty Sensex NSE today", max_items=15)
    st.metric("Feed Sentiment Score", f"{sc:+.2f}", "VADER (-1 Bearish to +1 Bullish)")
    render_news_cards(arts)


def page_all_stocks():
    nse_df, full_ok = load_nse_stock_list()
    st.title(f"📋 All Listed Stocks ({len(nse_df):,})")
    if not full_ok:
        st.caption("Showing core NSE list (NSE blocked cloud archive). Upload EQUITY_L.csv to your GitHub repo to lock in all 2,600+ permanently.")

    f1, f2 = st.columns([3, 1])
    q = f1.text_input("Search by Company Name or Symbol (e.g. TATA, BANK, HAL)").strip().upper()
    letter = f2.selectbox("Starting Letter", ["ALL"] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["0-9"])

    filt = nse_df.copy()
    if q:
        filt = filt[filt["SYMBOL"].str.upper().str.contains(q, na=False) | filt["NAME OF COMPANY"].str.upper().str.contains(q, na=False)]
    if letter == "0-9":
        filt = filt[filt["SYMBOL"].str[0].str.isdigit()]
    elif letter != "ALL":
        filt = filt[filt["SYMBOL"].str.upper().str.startswith(letter)]

    st.caption(f"Showing {len(filt):,} companies.")
    st.dataframe(filt[["SYMBOL", "NAME OF COMPANY", "TICKER"]].reset_index(drop=True), width="stretch", height=580, hide_index=True)


# ==============================================================================
# 8. MULTI-PAGE NAVIGATION ROUTER
# ==============================================================================
NAV_LIVE = st.Page(page_live_trades, title="Live AI Trades", icon="🔴", url_path="live", default=True)
NAV_ASK_AI = st.Page(page_ask_ai, title="Ask AI (Why & How)", icon="💬", url_path="ask-ai")
NAV_PLAN = st.Page(page_daily_plan, title="Today's AI Plan", icon="🧠", url_path="plan")
NAV_CHARTS = st.Page(page_charts, title="Stock Charts", icon="📈", url_path="charts")
NAV_SCREENER = st.Page(page_screener, title="AI Screener", icon="🔍", url_path="screener")
NAV_BACKTEST = st.Page(page_backtest, title="Backtest & Score", icon="🧪", url_path="backtest")
NAV_SANDBOX = st.Page(page_manual_sandbox, title="Manual Sandbox", icon="💼", url_path="sandbox")
NAV_NEWS = st.Page(page_news, title="Daily News", icon="📰", url_path="news")
NAV_ALL = st.Page(page_all_stocks, title="All Listed Stocks", icon="📋", url_path="stocks")

pg = st.navigation(
    {
        "Autonomous AI Desk": [NAV_LIVE, NAV_ASK_AI, NAV_PLAN],
        "Market Research": [NAV_CHARTS, NAV_SCREENER, NAV_NEWS, NAV_ALL],
        "Testing & Sandbox": [NAV_BACKTEST, NAV_SANDBOX],
    },
    position="sidebar",
)
pg.run()
