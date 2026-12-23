import io
import json
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime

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

# --- PAGE CONFIG & BLOOMBERG TERMINAL THEME ---
st.set_page_config(
    page_title="Quant Terminal v3 | Paper Trader",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0a0c10; color: #e6edf3; }
    section[data-testid="stSidebar"] { background-color: #11151c; border-right: 1px solid #222936; }
    h1, h2, h3 { color: #ff9800 !important; font-family: 'Courier New', monospace; letter-spacing: 0.4px; }
    div[data-testid="stMetric"] {
        background-color: #131822;
        border: 1px solid #232b3a;
        border-left: 3px solid #ff9800;
        padding: 10px 14px;
        border-radius: 6px;
    }
    .news-card, .explain-card {
        background-color: #131822;
        border: 1px solid #232b3a;
        border-radius: 6px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .explain-card { border-left: 3px solid #29b6f6; line-height: 1.6; }
    .news-card a { color: #58a6ff; text-decoration: none; font-weight: 600; font-size: 15px; }
    .news-meta { color: #8b949e; font-size: 12px; margin-top: 4px; font-family: monospace; }
    .badge-bull { background: #133929; color: #3fb950; padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 11px; }
    .badge-bear { background: #3d1a1f; color: #f85149; padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 11px; }
    .badge-neut { background: #2d2614; color: #d29922; padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 11px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- FALLBACK NSE STOCKS & WATCHLIST ---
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
TAPE_INDICES = {
    "NIFTY 50": "^NSEI",
    "SENSEX": "^BSESN",
    "BANK NIFTY": "^NSEBANK",
    "INDIA VIX": "^INDIAVIX",
    "USD/INR": "INR=X",
    "GOLD ETF": "GOLDBEES.NS",
}


# --- SESSION STATE FOR VIRTUAL PORTFOLIO ---
def init_portfolio():
    return {
        "starting_cash": 100000.0,
        "cash": 100000.0,
        "holdings": {},
        "avg_buy": {},
        "peak_price": {},
        "trades": [],
    }


if "portfolio" not in st.session_state:
    st.session_state.portfolio = init_portfolio()
state = st.session_state.portfolio
state.setdefault("peak_price", {})


# --- DATA HELPERS ---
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
        if "Close" in raw.columns.get_level_values(0):
            closes = raw["Close"]
        else:
            closes = raw
    elif "Close" in raw.columns:
        closes = raw[["Close"]].copy()
        if len(expected_tickers) == 1:
            closes.columns = [expected_tickers[0]]
    else:
        closes = raw
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=expected_tickers[0])
    return closes.dropna(axis=1, how="all").ffill()


# --- CACHED DATA LOADERS ---
@st.cache_data(ttl=86400)
def load_nse_stock_list():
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


@st.cache_data(ttl=600)
def load_ticker_tape():
    syms = list(TAPE_INDICES.values())
    try:
        raw = yf.download(syms, period="5d", auto_adjust=True, progress=False, threads=False)
        closes = extract_close_df(raw, syms)
    except Exception:
        return []
    results = []
    for label, sym in TAPE_INDICES.items():
        if sym in closes.columns:
            s = closes[sym].dropna()
            if len(s) >= 2:
                last_p, prev_p = float(s.iloc[-1]), float(s.iloc[-2])
                chg = ((last_p - prev_p) / prev_p) * 100 if prev_p else 0.0
                results.append((label, last_p, chg))
            elif len(s) == 1:
                results.append((label, float(s.iloc[-1]), 0.0))
    return results


@st.cache_data(ttl=600)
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

    if len(articles) < 5:
        try:
            yf_news = yf.Search(query, news_count=8).news or []
            for item in yf_news:
                title = item.get("title") or item.get("content", {}).get("title", "")
                link = item.get("link") or item.get("content", {}).get("canonicalUrl", {}).get("url", "#")
                source = item.get("publisher") or item.get("content", {}).get("provider", {}).get("displayName", "Yahoo Finance")
                if title and title not in seen:
                    seen.add(title)
                    score = analyzer.polarity_scores(title)["compound"]
                    articles.append({"title": title, "link": link, "source": source, "published": "Recent", "score": score})
        except Exception:
            pass

    avg_score = float(np.mean([a["score"] for a in articles])) if articles else 0.0
    return articles[:max_items], avg_score


# --- FEATURE ENGINEERING, REGIME & ENSEMBLE MODEL ---
def build_features(df, macro):
    df = flatten_ohlcv(df)
    price = df["Close"].astype(float)
    feat = pd.DataFrame(index=price.index)
    feat["ret_1d"] = price.pct_change(1)
    feat["ret_5d"] = price.pct_change(5)
    feat["ret_20d"] = price.pct_change(20)
    feat["ma_ratio"] = (price.rolling(10).mean() / price.rolling(50).mean()) - 1
    feat["vol_20"] = feat["ret_1d"].rolling(20).std()

    # RSI (14)
    delta = price.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))

    # ATR (14)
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


def detect_regime(latest_row):
    vix = float(latest_row["^INDIAVIX_lag"]) if "^INDIAVIX_lag" in latest_row and pd.notna(latest_row["^INDIAVIX_lag"]) else 15.0
    vol = float(latest_row["vol_20"]) if "vol_20" in latest_row and pd.notna(latest_row["vol_20"]) else 0.01
    ma = float(latest_row["ma_ratio"]) if "ma_ratio" in latest_row and pd.notna(latest_row["ma_ratio"]) else 0.0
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
    feature_cols = [c for c in feat.columns if c != "atr_14"]

    future_price = price.shift(-5)
    feat["target"] = pd.Series(
        np.where(future_price.isna(), np.nan, (future_price > price).astype(float)),
        index=price.index,
    )

    valid_latest = feat.dropna(subset=feature_cols)
    train_data = feat.dropna(subset=feature_cols + ["target"])
    if valid_latest.empty or len(train_data) < 50:
        return None

    latest_full = valid_latest.iloc[[-1]]
    latest_X = latest_full[feature_cols]
    X, y = train_data[feature_cols], train_data["target"].astype(int)
    split = int(len(X) * 0.80)

    # Out-of-sample evaluation
    rf_eval, gb_eval = fit_pair(X.iloc[:split], y.iloc[:split])
    p_test = (prob_of_one(rf_eval, X.iloc[split:]) + prob_of_one(gb_eval, X.iloc[split:])) / 2.0
    test_acc = float(((p_test >= 0.50).astype(int) == y.iloc[split:].values).mean())

    # Live ensemble fit on full completed history
    rf_live, gb_live = fit_pair(X, y)
    rf_prob = float(prob_of_one(rf_live, latest_X)[0])
    gb_prob = float(prob_of_one(gb_live, latest_X)[0])
    ens_prob = (rf_prob + gb_prob) / 2.0

    composite = (0.72 * ens_prob) + (0.28 * ((news_score + 1.0) / 2.0))
    regime = detect_regime(latest_full.iloc[0])

    if composite >= 0.58 and regime != "HIGH VOLATILITY":
        signal = "BULLISH"
    elif composite <= 0.42:
        signal = "BEARISH"
    else:
        signal = "NEUTRAL"

    # White-Box Explainability Bullets (HTML bold tags)
    row = latest_full.iloc[0]
    reasons = []
    if row["ma_ratio"] > 0.01:
        reasons.append(f"<b>Bullish Trend:</b> 10-day average is <b>{row['ma_ratio']*100:+.1f}%</b> above the 50-day average.")
    elif row["ma_ratio"] < -0.01:
        reasons.append(f"<b>Bearish Trend:</b> 10-day average is <b>{row['ma_ratio']*100:+.1f}%</b> below the 50-day average.")
    else:
        reasons.append("<b>Flat Trend:</b> Short- and medium-term moving averages are nearly equal.")

    rsi_v = float(row["rsi_14"])
    if rsi_v >= 70:
        reasons.append(f"<b>Overbought RSI ({rsi_v:.1f}):</b> Momentum is stretched; short-term pullback risk is elevated.")
    elif rsi_v <= 30:
        reasons.append(f"<b>Oversold RSI ({rsi_v:.1f}):</b> Heavy recent selling often precedes mean-reversion bounces.")
    else:
        reasons.append(f"<b>Balanced Momentum:</b> RSI(14) sits at <b>{rsi_v:.1f}</b> (neutral 30–70 zone).")

    if "^INDIAVIX_lag" in row and pd.notna(row["^INDIAVIX_lag"]):
        vix_v = float(row["^INDIAVIX_lag"])
        tone = "elevated fear — sizing reduced" if vix_v >= 20 else "calm volatility environment"
        reasons.append(f"<b>Macro Fear Gauge:</b> India VIX is <b>{vix_v:.1f}</b> ({tone}).")

    news_tone = "positive" if news_score >= 0.15 else ("negative" if news_score <= -0.15 else "mixed/neutral")
    reasons.append(f"<b>News Wire:</b> Recent headlines carry a <b>{news_tone}</b> sentiment score (<b>{news_score:+.2f}</b>).")

    boost_label = "XGBoost" if HAS_XGB else "GradBoost"
    reasons.append(f"<b>Ensemble Vote:</b> Random Forest (<b>{rf_prob*100:.1f}%</b>) + {boost_label} (<b>{gb_prob*100:.1f}%</b>) → <b>{ens_prob*100:.1f}%</b> 5-day upside odds.")

    importances = {}
    if rf_live is not None and gb_live is not None:
        importances = dict(zip(feature_cols, (rf_live.feature_importances_ + gb_live.feature_importances_) / 2.0))

    return {
        "rf_prob": rf_prob,
        "gb_prob": gb_prob,
        "ens_prob": ens_prob,
        "boost_name": boost_label,
        "test_acc": test_acc,
        "rsi": rsi_v,
        "atr_14": float(row["atr_14"]) if pd.notna(row["atr_14"]) else float(price.iloc[-1] * 0.02),
        "regime": regime,
        "composite": composite,
        "signal": signal,
        "reasons": reasons,
        "importances": importances,
    }


# --- WALK-FORWARD BACKTESTER WITH REALISTIC INDIAN COSTS ---
@st.cache_data(ttl=900)
def run_walk_forward_backtest(ticker, cost_pct=0.15, entry_thresh=0.52):
    df = load_ohlcv(ticker, "2y")
    if df.empty or len(df) < 180:
        return None

    macro = load_macro_df()
    feat, price = build_features(df, macro)
    feature_cols = [c for c in feat.columns if c != "atr_14"]
    feat["next_ret"] = price.pct_change().shift(-1)
    future_price = price.shift(-5)
    feat["target"] = pd.Series(
        np.where(future_price.isna(), np.nan, (future_price > price).astype(float)),
        index=price.index,
    )
    data = feat.dropna(subset=feature_cols + ["next_ret", "target"]).copy()
    if len(data) < 120:
        return None

    start_idx = int(len(data) * 0.55)
    positions, probs = [], []
    retrain_step = 20
    rf_m, gb_m = None, None

    for i in range(start_idx, len(data)):
        if rf_m is None or (i - start_idx) % retrain_step == 0:
            train_end = max(30, i - 5)
            X_tr = data[feature_cols].iloc[:train_end]
            y_tr = data["target"].iloc[:train_end].astype(int)
            rf_m, gb_m = fit_pair(X_tr, y_tr)

        X_cur = data[feature_cols].iloc[[i]]
        p = float((prob_of_one(rf_m, X_cur)[0] + prob_of_one(gb_m, X_cur)[0]) / 2.0)
        probs.append(p)
        positions.append(1 if p >= entry_thresh else 0)

    bt = pd.DataFrame(index=data.index[start_idx:])
    bt["pos"] = positions
    bt["prob"] = probs
    bt["bh_ret"] = data["next_ret"].iloc[start_idx:].values
    bt["trade_change"] = bt["pos"].diff().abs().fillna(bt["pos"].iloc[0])
    bt["strat_ret"] = (bt["pos"] * bt["bh_ret"]) - (bt["trade_change"] * (cost_pct / 100.0))

    bt["Strategy (₹1L)"] = 100000.0 * (1.0 + bt["strat_ret"]).cumprod()
    bt["Buy & Hold (₹1L)"] = 100000.0 * (1.0 + bt["bh_ret"]).cumprod()

    def calc_metrics(ret_series, equity_series):
        tot_ret = (equity_series.iloc[-1] / 100000.0 - 1.0) * 100
        std = ret_series.std()
        sharpe = (ret_series.mean() / std) * np.sqrt(252) if std and std > 0 else 0.0
        dd = ((equity_series / equity_series.cummax()) - 1.0).min() * 100
        active_days = ret_series[ret_series != 0]
        win_rate = (active_days > 0).mean() * 100 if len(active_days) > 0 else 0.0
        gains = active_days[active_days > 0].sum()
        losses = abs(active_days[active_days < 0].sum())
        pf = (gains / losses) if losses > 0 else (2.0 if gains > 0 else 0.0)
        return {"Return (%)": tot_ret, "Sharpe": sharpe, "Max DD (%)": dd, "Win Rate (%)": win_rate, "Profit Factor": pf}

    return bt, calc_metrics(bt["strat_ret"], bt["Strategy (₹1L)"]), calc_metrics(bt["bh_ret"], bt["Buy & Hold (₹1L)"]), int(bt["trade_change"].sum())


# --- AI WATCHLIST SCREENER ---
@st.cache_data(ttl=900)
def scan_watchlist(watchlist_tickers):
    rows = []
    macro = load_macro_df()
    raw = yf.download(watchlist_tickers, period="2y", auto_adjust=True, progress=False, threads=False)
    for t in watchlist_tickers:
        try:
            if isinstance(raw.columns, pd.MultiIndex):
                cols = {
                    col: raw[col][t]
                    for col in ["Open", "High", "Low", "Close", "Volume"]
                    if col in raw.columns.get_level_values(0) and t in raw[col].columns
                }
                sub = flatten_ohlcv(pd.DataFrame(cols))
            else:
                sub = flatten_ohlcv(raw)

            if len(sub) < 90:
                continue

            feat, price = build_features(sub, macro)
            fcols = [c for c in feat.columns if c != "atr_14"]
            future = price.shift(-5)
            feat["target"] = pd.Series(
                np.where(future.isna(), np.nan, (future > price).astype(float)),
                index=price.index,
            )
            valid_latest = feat.dropna(subset=fcols)
            train = feat.dropna(subset=fcols + ["target"])
            if valid_latest.empty or len(train) < 50:
                continue

            latest_full = valid_latest.iloc[[-1]]
            rf, gb = fit_pair(train[fcols], train["target"].astype(int))
            prob = float((prob_of_one(rf, latest_full[fcols])[0] + prob_of_one(gb, latest_full[fcols])[0]) / 2.0)
            regime = detect_regime(latest_full.iloc[0])
            rsi_v = float(latest_full["rsi_14"].iloc[0])
            ret5 = float(latest_full["ret_5d"].iloc[0]) * 100
            last_p = float(price.iloc[-1])
            sig = "BULLISH" if prob >= 0.57 and regime != "HIGH VOLATILITY" else ("BEARISH" if prob <= 0.43 else "NEUTRAL")
            rows.append({
                "Ticker": t, "Price (₹)": round(last_p, 2), "5D Chg (%)": round(ret5, 2),
                "RSI(14)": round(rsi_v, 1), "Regime": regime,
                "AI Up Prob (%)": round(prob * 100, 1), "Signal": sig,
            })
        except Exception:
            continue

    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.sort_values("AI Up Prob (%)", ascending=False).reset_index(drop=True)
    return out


# --- BLOOMBERG-STYLE PLOTLY CHART BUILDER ---
def build_terminal_chart(df, ticker, chart_type, overlays, show_volume, show_rsi, show_macd):
    df = df.dropna(subset=[c for c in ["Open", "High", "Low", "Close"] if c in df.columns]).copy()
    sub_panels = []
    if show_volume and "Volume" in df.columns:
        sub_panels.append("Volume")
    if show_rsi:
        sub_panels.append("RSI (14)")
    if show_macd:
        sub_panels.append("MACD")

    total_rows = 1 + len(sub_panels)
    row_heights = [1.0] if total_rows == 1 else ([0.72, 0.28] if total_rows == 2 else ([0.58, 0.21, 0.21] if total_rows == 3 else [0.50, 0.16, 0.17, 0.17]))

    fig = make_subplots(
        rows=total_rows, cols=1, shared_xaxes=True, vertical_spacing=0.04,
        row_heights=row_heights, subplot_titles=[f"{ticker} — {chart_type}"] + sub_panels,
    )

    if chart_type == "Candlestick":
        fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name=ticker, increasing_line_color="#00c805", decreasing_line_color="#ff3b30"), row=1, col=1)
    elif chart_type == "Heikin-Ashi":
        ha_close = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0
        ha_open = np.zeros(len(df))
        ha_open[0] = (df["Open"].iloc[0] + df["Close"].iloc[0]) / 2.0
        for i in range(1, len(df)):
            ha_open[i] = (ha_open[i - 1] + ha_close.iloc[i - 1]) / 2.0
        ha_open_s = pd.Series(ha_open, index=df.index)
        fig.add_trace(go.Candlestick(
            x=df.index, open=ha_open_s,
            high=pd.concat([df["High"], ha_open_s, ha_close], axis=1).max(axis=1),
            low=pd.concat([df["Low"], ha_open_s, ha_close], axis=1).min(axis=1),
            close=ha_close, name="Heikin-Ashi", increasing_line_color="#00e5ff", decreasing_line_color="#ff5252"
        ), row=1, col=1)
    elif chart_type == "OHLC Bars":
        fig.add_trace(go.Ohlc(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name=ticker, increasing_line_color="#00c805", decreasing_line_color="#ff3b30"), row=1, col=1)
    elif chart_type == "Area":
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"], mode="lines", name=ticker, line=dict(color="#ff9800", width=2), fill="tozeroy", fillcolor="rgba(255, 152, 0, 0.14)"), row=1, col=1)
    else:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"], mode="lines", name=ticker, line=dict(color="#ff9800", width=2.2)), row=1, col=1)

    if "SMA 20" in overlays:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(20).mean(), name="SMA 20", line=dict(color="#29b6f6", width=1.4)), row=1, col=1)
    if "SMA 50" in overlays:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(50).mean(), name="SMA 50", line=dict(color="#ab47bc", width=1.4)), row=1, col=1)
    if "EMA 20" in overlays:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].ewm(span=20).mean(), name="EMA 20", line=dict(color="#ffee58", width=1.4, dash="dot")), row=1, col=1)
    if "Bollinger Bands" in overlays:
        mid, std = df["Close"].rolling(20).mean(), df["Close"].rolling(20).std()
        fig.add_trace(go.Scatter(x=df.index, y=mid + 2 * std, name="BB Upper", line=dict(color="#78909c", width=1, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=mid - 2 * std, name="BB Lower", line=dict(color="#78909c", width=1, dash="dash"), fill="tonexty", fillcolor="rgba(120, 144, 156, 0.10)"), row=1, col=1)

    curr_row = 2
    if "Volume" in sub_panels:
        vol_colors = np.where(df["Close"] >= df["Open"], "rgba(0, 200, 5, 0.55)", "rgba(255, 59, 48, 0.55)")
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=vol_colors), row=curr_row, col=1)
        curr_row += 1
    if "RSI (14)" in sub_panels:
        delta = df["Close"].diff()
        rsi = 100 - (100 / (1 + (delta.clip(lower=0).rolling(14).mean() / (-delta.clip(upper=0)).rolling(14).mean().replace(0, np.nan))))
        fig.add_trace(go.Scatter(x=df.index, y=rsi, name="RSI 14", line=dict(color="#ff9800", width=1.6)), row=curr_row, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="#ff5252", row=curr_row, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#00c805", row=curr_row, col=1)
        curr_row += 1
    if "MACD" in sub_panels:
        macd = df["Close"].ewm(span=12).mean() - df["Close"].ewm(span=26).mean()
        sig = macd.ewm(span=9).mean()
        hist = macd - sig
        fig.add_trace(go.Bar(x=df.index, y=hist, name="MACD Hist", marker_color=np.where(hist >= 0, "#00c805", "#ff3b30")), row=curr_row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=macd, name="MACD", line=dict(color="#29b6f6", width=1.4)), row=curr_row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=sig, name="Signal", line=dict(color="#ff9800", width=1.4)), row=curr_row, col=1)

    fig.update_layout(
        height=470 + (150 * len(sub_panels)),
        paper_bgcolor="#0a0c10", plot_bgcolor="#0e1117",
        font=dict(color="#e6edf3", family="monospace", size=12),
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=12, r=12, t=42, b=12),
    )
    fig.update_xaxes(gridcolor="#1f242d", showgrid=True)
    fig.update_yaxes(gridcolor="#1f242d", showgrid=True)
    return fig


def render_news_cards(articles):
    if not articles:
        st.info("No headlines found right now.")
        return
    for art in articles:
        if art["score"] >= 0.15:
            badge = f'<span class="badge-bull">BULLISH ({art["score"]:+.2f})</span>'
        elif art["score"] <= -0.15:
            badge = f'<span class="badge-bear">BEARISH ({art["score"]:+.2f})</span>'
        else:
            badge = f'<span class="badge-neut">NEUTRAL ({art["score"]:+.2f})</span>'
        st.markdown(
            f'<div class="news-card"><a href="{art["link"]}" target="_blank">{art["title"]}</a>'
            f'<div class="news-meta">{badge} &nbsp;•&nbsp; {art["source"]} &nbsp;•&nbsp; {art["published"]}</div></div>',
            unsafe_allow_html=True,
        )


# --- LOAD DIRECTORY & SIDEBAR ---
nse_df, loaded_full_nse = load_nse_stock_list()
nse_df["DISPLAY"] = nse_df["SYMBOL"] + " — " + nse_df["NAME OF COMPANY"]

with st.sidebar:
    st.title("⚡ QUANT TERMINAL v3")
    st.caption("Educational Paper-Trading Sandbox (Delayed NSE Quotes)")
    st.success(f"NSE Directory: {len(nse_df):,} stocks" if loaded_full_nse else f"Directory: {len(nse_df)} Top NSE Stocks")

    selected_label = st.selectbox("🔎 Search Listed NSE Stock", options=nse_df["DISPLAY"].tolist(), index=0)
    selected_row = nse_df[nse_df["DISPLAY"] == selected_label].iloc[0]
    active_ticker = selected_row["TICKER"]
    active_company = selected_row["NAME OF COMPANY"]

    custom_ticker = st.text_input("Or Type Any Ticker (e.g. ZOMATO.NS, NVDA)", value="").strip().upper()
    if custom_ticker:
        active_ticker = custom_ticker
        active_company = custom_ticker

    st.divider()
    st.subheader("📈 Chart Controls")
    chart_type = st.selectbox("Graph Style", ["Candlestick", "Heikin-Ashi", "OHLC Bars", "Line", "Area"])
    timeframe = st.selectbox("Timeframe", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)
    overlays = st.multiselect("Price Overlays", ["SMA 20", "SMA 50", "EMA 20", "Bollinger Bands"], default=["SMA 20", "SMA 50"])
    show_volume = st.checkbox("Volume Panel", value=True)
    show_rsi = st.checkbox("RSI (14) Panel", value=True)
    show_macd = st.checkbox("MACD Panel", value=False)

    st.divider()
    st.subheader("🛡️ Risk & Backup")
    trailing_stop_pct = st.slider("Trailing Stop-Loss (%)", 2, 20, 8) / 100.0
    risk_per_trade_pct = st.slider("ATR Risk Per Trade (%)", 1, 5, 2) / 100.0

    st.download_button(
        "💾 Save Portfolio Backup (JSON)",
        data=json.dumps(state, indent=2),
        file_name="quant_paper_portfolio.json",
        mime="application/json",
        width="stretch",
    )
    uploaded_backup = st.file_uploader("Restore Saved Backup", type=["json"], label_visibility="collapsed")
    if uploaded_backup is not None and st.button("📂 Load Uploaded Portfolio", width="stretch"):
        try:
            loaded_state = json.load(uploaded_backup)
            loaded_state.setdefault("peak_price", {})
            st.session_state.portfolio = loaded_state
            st.success("Portfolio restored!")
            st.rerun()
        except Exception:
            st.error("Invalid backup file.")

    if st.button("Reset Virtual ₹1,00,000", width="stretch"):
        st.session_state.portfolio = init_portfolio()
        st.rerun()

# --- HEADER & MARKET TICKER TAPE ---
st.title("📊 QUANT MARKET PORTAL")
tape_data = load_ticker_tape()
if tape_data:
    cols = st.columns(len(tape_data))
    for col, (lbl, val, chg) in zip(cols, tape_data):
        col.metric(lbl, f"{val:,.2f}", f"{chg:+.2f}%")

# --- 6 NAVIGATION TABS ---
tab_chart, tab_screener, tab_backtest, tab_paper, tab_news, tab_dir = st.tabs([
    "📈 Terminal & AI",
    "🔍 AI Screener",
    "🧪 Backtest & Scorecard",
    "💼 Paper Desk & Heatmap",
    "📰 Daily News",
    "📋 All Stocks",
])

ohlcv = load_ohlcv(active_ticker, timeframe)
stock_news, stock_news_score = fetch_daily_news(f"{active_company} stock India", max_items=8)
quant = run_ensemble_quant(active_ticker, stock_news_score) if not ohlcv.empty else None

# ==================== TAB 1: TERMINAL & ENSEMBLE AI ====================
with tab_chart:
    if ohlcv.empty:
        st.error(f"Could not load price data for `{active_ticker}`.")
    else:
        latest_close = float(ohlcv["Close"].iloc[-1])
        prev_close = float(ohlcv["Close"].iloc[-2]) if len(ohlcv) >= 2 else latest_close
        day_chg = ((latest_close - prev_close) / prev_close) * 100 if prev_close else 0.0

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"{active_ticker} Price", f"₹{latest_close:,.2f}", f"{day_chg:+.2f}%")
        if quant:
            k2.metric("Market Regime", quant["regime"], f"RSI(14): {quant['rsi']:.1f}")
            k3.metric("Ensemble AI Signal", quant["signal"], f"Up Prob: {quant['ens_prob']*100:.1f}%")
            k4.metric("Quant Score / Test Acc", f"{quant['composite']*100:.1f} / 100", f"Test Acc: {quant['test_acc']*100:.1f}%")
        else:
            k2.metric("Period High", f"₹{float(ohlcv['High'].max()):,.2f}")
            k3.metric("Period Low", f"₹{float(ohlcv['Low'].min()):,.2f}")
            k4.metric("News Sentiment", f"{stock_news_score:+.2f}")

        st.plotly_chart(build_terminal_chart(ohlcv, active_ticker, chart_type, overlays, show_volume, show_rsi, show_macd), width="stretch")

        c_left, c_right = st.columns([3, 2])
        with c_left:
            st.subheader("🧠 Why This AI Signal?")
            if quant:
                bullet_html = "".join(f"<li>{r}</li>" for r in quant["reasons"])
                st.markdown(f'<div class="explain-card"><ul style="margin:0;padding-left:18px;">{bullet_html}</ul></div>', unsafe_allow_html=True)
            else:
                st.info("Need at least 90 trading days of history to run the ensemble model.")

        with c_right:
            st.subheader("🏛️ Fundamental Snapshot")
            fund = load_fundamentals(active_ticker)
            if fund:
                mcap = fund.get("Market Cap")
                mcap_str = f"₹{mcap/1e7:,.0f} Cr" if mcap else "N/A"
                pe_str = f"{fund['P/E Ratio']:.2f}" if fund.get("P/E Ratio") else "N/A"
                roe_str = f"{fund['ROE (%)']:.1f}%" if fund.get("ROE (%)") else "N/A"
                hi_52 = f"₹{fund['52W High']:,.2f}" if fund.get("52W High") else "N/A"
                lo_52 = f"₹{fund['52W Low']:,.2f}" if fund.get("52W Low") else "N/A"
                f_df = pd.DataFrame([
                    {"Metric": "Sector / Category", "Value": str(fund.get("Sector", "N/A"))},
                    {"Metric": "Market Cap", "Value": mcap_str},
                    {"Metric": "P/E Ratio", "Value": pe_str},
                    {"Metric": "Return on Equity (ROE)", "Value": roe_str},
                    {"Metric": "52W High / Low", "Value": f"{hi_52} / {lo_52}"},
                ])
                st.dataframe(f_df, width="stretch", hide_index=True)

        st.subheader(f"📰 Latest Headlines for {active_ticker}")
        render_news_cards(stock_news[:4])


# ==================== TAB 2: AI WATCHLIST SCREENER ====================
with tab_screener:
    st.subheader("🔍 AI Watchlist Screener (Ensemble Ranker)")
    st.caption("Scans your watchlist using Random Forest + Boosting + Market Regime Detection and ranks highest conviction first.")
    wl_choices = st.multiselect("Watchlist Tickers", options=nse_df["TICKER"].tolist(), default=[t for t in DEFAULT_SCREENER if t in nse_df["TICKER"].tolist()])

    if st.button("⚡ Run AI Screener Scan", type="primary"):
        if not wl_choices:
            st.warning("Pick at least one ticker to scan.")
        else:
            with st.spinner(f"Scanning {len(wl_choices)} stocks with Ensemble AI..."):
                scan_df = scan_watchlist(wl_choices)
            if not scan_df.empty:
                st.dataframe(scan_df, width="stretch", hide_index=True)
            else:
                st.warning("No valid results returned. Try again in a moment.")


# ==================== TAB 3: WALK-FORWARD BACKTEST & SCORECARD ====================
with tab_backtest:
    st.subheader(f"🧪 Walk-Forward Backtest & Quant Scorecard — {active_ticker}")
    st.caption("Retrains the Ensemble AI every 20 trading days on past data only (no look-ahead leak) and deducts realistic Indian trading costs.")
    bc1, bc2 = st.columns(2)
    cost_pct = bc1.slider("Transaction Cost + Slippage per Trade (%)", 0.0, 0.50, 0.15, 0.05)
    entry_thresh = bc2.slider("AI Buy Probability Threshold", 0.45, 0.65, 0.52, 0.01)

    if st.button("▶️ Run Walk-Forward Backtest", type="primary"):
        with st.spinner("Running out-of-sample walk-forward simulation..."):
            bt_res = run_walk_forward_backtest(active_ticker, cost_pct=cost_pct, entry_thresh=entry_thresh)
        if bt_res is None:
            st.warning("Not enough 2-year history to run a walk-forward backtest on this ticker.")
        else:
            bt_df, s_m, b_m, n_trades = bt_res
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("AI Strategy Return", f"{s_m['Return (%)']:+.2f}%", f"vs B&H: {b_m['Return (%)']:+.2f}%")
            m2.metric("Sharpe Ratio", f"{s_m['Sharpe']:.2f}", f"B&H: {b_m['Sharpe']:.2f}")
            m3.metric("Max Drawdown", f"{s_m['Max DD (%)']:.2f}%", f"B&H: {b_m['Max DD (%)']:.2f}%")
            m4.metric("Win Rate / Profit Factor", f"{s_m['Win Rate (%)']:.1f}%", f"PF: {s_m['Profit Factor']:.2f} ({n_trades} switches)")

            efig = go.Figure()
            efig.add_trace(go.Scatter(x=bt_df.index, y=bt_df["Strategy (₹1L)"], name="Ensemble AI (Net of Costs)", line=dict(color="#00e5ff", width=2.2)))
            efig.add_trace(go.Scatter(x=bt_df.index, y=bt_df["Buy & Hold (₹1L)"], name="Buy & Hold Benchmark", line=dict(color="#ff9800", width=1.8, dash="dot")))
            efig.update_layout(
                height=380, paper_bgcolor="#0a0c10", plot_bgcolor="#0e1117",
                font=dict(color="#e6edf3", family="monospace"),
                yaxis_title="Virtual Equity (₹)",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=12, r=12, t=30, b=12),
            )
            st.plotly_chart(efig, width="stretch")


# ==================== TAB 4: PAPER DESK, ATR SIZING & CORRELATION HEATMAP ====================
with tab_paper:
    st.subheader("💼 Virtual Paper-Trading Desk (₹1,00,000 Sandbox)")
    if not ohlcv.empty:
        live_price = float(ohlcv["Close"].iloc[-1])
        atr_val = quant["atr_14"] if quant and quant["atr_14"] > 0 else live_price * 0.02
        risk_budget = state["cash"] * risk_per_trade_pct
        atr_suggested_qty = max(1, int(risk_budget // (2.0 * atr_val))) if atr_val > 0 else 1
        max_affordable = int(state["cash"] // live_price) if live_price > 0 else 0
        suggested_qty = min(atr_suggested_qty, max_affordable) if max_affordable > 0 else 1

        st.info(f"**ATR Volatility Sizer for `{active_ticker}`:** 14-day ATR is **₹{atr_val:.2f}**. At **{risk_per_trade_pct*100:.0f}%** virtual risk budget, suggested position size is **{suggested_qty} shares** (capped by available cash).")

        c_t1, c_t2, c_t3 = st.columns([2, 1, 1])
        with c_t1:
            qty_input = st.number_input("Quantity (Virtual Shares)", min_value=1, value=max(1, suggested_qty), step=1)
        with c_t2:
            st.write("")
            st.write("")
            if st.button("🟢 Paper BUY", type="primary", width="stretch"):
                cost = qty_input * live_price
                if state["cash"] >= cost:
                    prev_q = state["holdings"].get(active_ticker, 0)
                    prev_a = state["avg_buy"].get(active_ticker, 0.0)
                    state["cash"] -= cost
                    new_q = prev_q + qty_input
                    state["holdings"][active_ticker] = new_q
                    state["avg_buy"][active_ticker] = ((prev_q * prev_a) + cost) / new_q
                    state["peak_price"][active_ticker] = max(state["peak_price"].get(active_ticker, live_price), live_price)
                    state["trades"].append({"Time": datetime.now().strftime("%Y-%m-%d %H:%M"), "Action": "BUY", "Asset": active_ticker, "Qty": qty_input, "Price (₹)": round(live_price, 2)})
                    st.success(f"Bought {qty_input} virtual shares of {active_ticker} @ ₹{live_price:,.2f}")
                else:
                    st.warning("Not enough virtual cash.")
        with c_t3:
            st.write("")
            st.write("")
            if st.button("🔴 Paper SELL", width="stretch"):
                owned = state["holdings"].get(active_ticker, 0)
                if owned >= qty_input:
                    state["cash"] += qty_input * live_price
                    state["holdings"][active_ticker] = owned - qty_input
                    if state["holdings"][active_ticker] == 0:
                        state["avg_buy"][active_ticker] = 0.0
                        state["peak_price"].pop(active_ticker, None)
                    state["trades"].append({"Time": datetime.now().strftime("%Y-%m-%d %H:%M"), "Action": "SELL", "Asset": active_ticker, "Qty": qty_input, "Price (₹)": round(live_price, 2)})
                    st.success(f"Sold {qty_input} virtual shares of {active_ticker} @ ₹{live_price:,.2f}")
                else:
                    st.warning(f"You hold {owned} virtual shares of {active_ticker}.")

    held_tickers = [t for t, q in state["holdings"].items() if q > 0]
    holdings_rows, total_holdings_val = [], 0.0

    if held_tickers:
        h_raw = yf.download(held_tickers, period="5d", auto_adjust=True, progress=False, threads=False)
        h_close = extract_close_df(h_raw, held_tickers)

        for t in held_tickers:
            qty = state["holdings"][t]
            avg_p = state["avg_buy"].get(t, 0.0)
            cur_p = float(h_close[t].dropna().iloc[-1]) if t in h_close.columns and not h_close[t].dropna().empty else avg_p
            peak_p = max(state["peak_price"].get(t, cur_p), cur_p)
            state["peak_price"][t] = peak_p
            trail_stop_price = peak_p * (1.0 - trailing_stop_pct)
            mkt_val = qty * cur_p
            total_holdings_val += mkt_val
            ret_pct = ((cur_p - avg_p) / avg_p) * 100 if avg_p > 0 else 0.0
            status = "⚠️ TRAILING STOP HIT" if cur_p <= trail_stop_price else f"Safe (Stop ₹{trail_stop_price:,.2f})"
            holdings_rows.append({
                "Asset": t, "Qty": qty, "Avg Buy (₹)": round(avg_p, 2),
                "Current (₹)": round(cur_p, 2), "Peak (₹)": round(peak_p, 2),
                "Value (₹)": round(mkt_val, 2), "Return (%)": f"{ret_pct:+.2f}%", "Trailing Stop": status,
            })

    total_val = state["cash"] + total_holdings_val
    pnl = total_val - state["starting_cash"]
    p1, p2, p3 = st.columns(3)
    p1.metric("Total Virtual Portfolio", f"₹{total_val:,.2f}", f"₹{pnl:+,.2f}")
    p2.metric("Virtual Cash Available", f"₹{state['cash']:,.2f}")
    p3.metric("Open Positions", len(held_tickers))

    if holdings_rows:
        st.subheader("Current Virtual Holdings (With Trailing Stop)")
        st.dataframe(pd.DataFrame(holdings_rows), width="stretch", hide_index=True)

    st.subheader("🔥 Portfolio Diversification & Correlation Heatmap")
    hm_default = held_tickers if len(held_tickers) >= 2 else ["NIFTYBEES.NS", "GOLDBEES.NS", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
    hm_tickers = st.multiselect("Assets to check correlation (1Y daily returns)", options=nse_df["TICKER"].tolist(), default=[t for t in hm_default if t in nse_df["TICKER"].tolist()])
    if len(hm_tickers) >= 2:
        corr_raw = yf.download(hm_tickers, period="1y", auto_adjust=True, progress=False, threads=False)
        corr_close = extract_close_df(corr_raw, hm_tickers).dropna()
        if not corr_close.empty and corr_close.shape[1] >= 2:
            corr_mat = corr_close.pct_change().dropna().corr().round(2)
            hfig = go.Figure(data=go.Heatmap(
                z=corr_mat.values, x=corr_mat.columns, y=corr_mat.index,
                colorscale="RdBu_r", zmin=-1, zmax=1, text=corr_mat.values, texttemplate="%{text}"
            ))
            hfig.update_layout(height=360, paper_bgcolor="#0a0c10", plot_bgcolor="#0e1117", font=dict(color="#e6edf3", family="monospace"), margin=dict(l=12, r=12, t=20, b=12))
            st.plotly_chart(hfig, width="stretch")

    st.subheader("Paper Trade Log")
    if state["trades"]:
        st.dataframe(pd.DataFrame(state["trades"]), width="stretch", hide_index=True)
    else:
        st.info("No virtual trades yet.")


# ==================== TAB 5: DAILY NEWS WIRE ====================
with tab_news:
    st.subheader("📰 Daily Market Headlines Wire")
    news_topic = st.radio("Filter Feed", ["India Stock Market (Nifty / Sensex)", "Global Markets & Macro", f"Selected Stock ({active_ticker})"], horizontal=True)
    if news_topic.startswith("India"):
        wire_articles, wire_score = fetch_daily_news("Indian stock market Nifty Sensex NSE today", max_items=15)
    elif news_topic.startswith("Global"):
        wire_articles, wire_score = fetch_daily_news("global stock market Federal Reserve RBI inflation gold", max_items=15)
    else:
        wire_articles, wire_score = stock_news, stock_news_score
    st.metric("Overall Feed Sentiment", f"{wire_score:+.2f}", "VADER Score (-1 Bearish to +1 Bullish)")
    render_news_cards(wire_articles)


# ==================== TAB 6: ALL LISTED STOCKS ====================
with tab_dir:
    st.subheader("📋 NSE Listed Equities Directory")
    search_text = st.text_input("Filter by company name or symbol (e.g. TATA, BANK, PHARMA)").strip().upper()
    filtered = nse_df[nse_df["SYMBOL"].str.upper().str.contains(search_text, na=False) | nse_df["NAME OF COMPANY"].str.upper().str.contains(search_text, na=False)] if search_text else nse_df
    st.caption(f"Showing {len(filtered):,} stocks.")
    st.dataframe(filtered[["SYMBOL", "NAME OF COMPANY", "TICKER"]], width="stretch", hide_index=True)
