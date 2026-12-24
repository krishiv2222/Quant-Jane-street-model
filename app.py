import concurrent.futures
import io
import json
import os
import re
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
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# ==============================================================================
# 1. CONFIG & CLEAN FINTECH THEME
# ==============================================================================
GITHUB_REPO = "krishiv2222/Quant-Jane-street-model"
GITHUB_BRANCH = "main"
IST = timezone(timedelta(hours=5, minutes=30))

st.set_page_config(
    page_title="₹1Cr Quant AI Desk",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #0b1120; color: #f1f5f9; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    section[data-testid="stSidebar"] { background-color: #0f172a; border-right: 1px solid #1e293b; }
    h1, h2, h3 { color: #f8fafc !important; font-weight: 700 !important; letter-spacing: -0.3px; }
    div[data-testid="stMetric"] { background-color: #131c31; border: 1px solid #1e293b; border-radius: 12px; padding: 14px 16px; }
    .clean-card { background-color: #131c31; border: 1px solid #1e293b; border-radius: 12px; padding: 16px 18px; margin-bottom: 12px; }
    .live-pill { display: inline-block; background: rgba(16,185,129,0.15); color: #34d399; border: 1px solid rgba(16,185,129,0.35); padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
    .warn-pill { display: inline-block; background: rgba(244,63,94,0.15); color: #fb7185; border: 1px solid rgba(244,63,94,0.35); padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
    .badge-buy { background: rgba(16,185,129,0.16); color: #34d399; padding: 3px 9px; border-radius: 6px; font-weight: 700; font-size: 12px; }
    .badge-sell { background: rgba(244,63,94,0.16); color: #fb7185; padding: 3px 9px; border-radius: 6px; font-weight: 700; font-size: 12px; }
    .badge-core { background: rgba(56,189,248,0.16); color: #38bdf8; padding: 3px 9px; border-radius: 6px; font-weight: 700; font-size: 12px; }
    .news-card { background-color: #131c31; border: 1px solid #1e293b; border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; }
    .news-card a { color: #60a5fa; text-decoration: none; font-weight: 600; font-size: 15px; }
    .news-meta { color: #94a3b8; font-size: 12px; margin-top: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

FALLBACK_STOCKS = [
    ("LIQUIDCASE", "Zerodha Nifty 1D Rate Liquid ETF (Money Market)"),
    ("LTGILTBEES", "Nippon India 8-13 Yr G-Sec Long Term Gilt"),
    ("NIFTYBEES", "Nippon India ETF Nifty 50 BeES"),
    ("GOLDBEES", "Nippon India ETF Gold BeES"),
    ("SILVERBEES", "Nippon India Silver ETF"),
    ("RELIANCE", "Reliance Industries Limited"),
    ("TCS", "Tata Consultancy Services Limited"),
    ("HDFCBANK", "HDFC Bank Limited"),
    ("ICICIBANK", "ICICI Bank Limited"),
    ("BHARTIARTL", "Bharti Airtel Limited"),
    ("SBIN", "State Bank of India"),
    ("INFY", "Infosys Limited"),
    ("ITC", "ITC Limited"),
    ("LT", "Larsen & Toubro Limited"),
    ("BAJFINANCE", "Bajaj Finance Limited"),
    ("SUNPHARMA", "Sun Pharmaceutical Industries Limited"),
    ("HAL", "Hindustan Aeronautics Limited"),
    ("TRENT", "Trent Limited"),
    ("TATAMOTORS", "Tata Motors Limited"),
    ("TATASTEEL", "Tata Steel Limited"),
    ("WIPRO", "Wipro Limited"),
    ("MARUTI", "Maruti Suzuki India Limited"),
    ("ADANIENT", "Adani Enterprises Limited"),
]

COMMON_US_TICKERS = {"AAPL", "NVDA", "TSLA", "MSFT", "GOOGL", "AMZN", "META", "NFLX", "AMD", "JPM", "AXP"}
CHAT_STOPWORDS = {
    "THE", "AND", "FOR", "ARE", "BUT", "NOT", "YOU", "ALL", "CAN", "HAD", "HER", "WAS", "ONE", "OUR", "OUT",
    "DAY", "GET", "HAS", "HIM", "HIS", "HOW", "MAN", "NEW", "NOW", "OLD", "SEE", "TWO", "WAY", "WHO", "BOY",
    "DID", "ITS", "LET", "PUT", "SAY", "SHE", "TOO", "USE", "WHY", "BUY", "SELL", "HOLD", "WHAT", "WHEN",
    "WITH", "FROM", "THIS", "THAT", "HAVE", "WILL", "YOUR", "BEST", "GOOD", "RISK", "PLAN", "FUND", "GOLD",
    "BANK", "CASH", "MARKET", "STOCK", "STOCKS", "TRADE", "TRADES", "PROFIT", "LOSS", "PRICE", "TODAY",
    "ABOUT", "EXPLAIN", "TELL", "GIVE", "SHOW", "CHECK", "SHOULD", "WOULD", "COULD", "VAR", "CVAR", "RSI",
    "EMA", "SMA", "ATR", "VWAP", "BETA", "SHARPE", "KELLY", "NIFTY", "SENSEX", "INDIA", "INDIAN", "MUTUAL",
    "MONEY", "BOND", "BONDS", "CRORE", "LAKH", "PORTFOLIO", "STRATEGY", "PATTERN", "PATTERNS", "HIGH", "LOW",
    "COMPARE", "PLATFORM", "PLATFORMS",
}

FINANCE_GLOSSARY = {
    "kelly": "**Quarter-Kelly Formula:** Full Kelly is `f* = (p·b - (1 - p)) / b`, where `p` is win probability and `b` is reward-to-risk ratio (`1.75` here). Institutions scale it by **0.25 (Quarter-Kelly)** to capture compounding while cutting drawdowns.",
    "var": "**Value at Risk (95% VaR) & CVaR:** 95% Daily VaR estimates the worst loss expected on a normal day (19 out of 20 trading days). **CVaR (Expected Shortfall)** averages losses on the worst 5% crash days.",
    "sharpe": "**Sharpe & Sortino Ratios:** **Sharpe** = `(Return - Risk-Free Rate) / Total Volatility`. **Sortino** only penalizes downside volatility, ignoring upside rallies.",
    "vwap": "**VWAP (Volume-Weighted Average Price):** The average price paid throughout the day weighted by volume. Trading above intraday VWAP signals net institutional buying pressure.",
    "atr": "**ATR (Average True Range):** Measures a stock's average daily price swing in ₹. Your desk uses `2.0 × ATR` for trailing stop-losses and `3.5 × ATR` for take-profit targets.",
    "rsi": "**RSI (Relative Strength Index, 14-period):** Momentum oscillator from 0 to 100. Above 70 indicates overbought conditions; below 30 indicates oversold conditions.",
    "beta": "**Portfolio Beta (vs Nifty 50):** Measures market sensitivity. A Beta of `1.0` moves in lockstep with Nifty 50; `0.5` means half as much swing during market drops.",
    "circuit breaker": "**Drawdown Circuit Breaker:** If your ₹1 Crore portfolio drops **6%** from its peak equity, the bot halts new equity buys and shifts capital into Money Market (`LIQUIDCASE.NS`) and Gold.",
}

for key, default in [
    ("selected_trade_idx", None),
    ("chat_history", []),
    ("chart_ticker", "RELIANCE.NS"),
    ("user_gemini_key", ""),
    ("gemini_route_cache", {}),
]:
    st.session_state.setdefault(key, default)


# ==============================================================================
# 2. TIMEOUT HELPER, DATA LOADERS & LIVE GITHUB SYNC
# ==============================================================================
def run_with_timeout(fn, timeout_sec):
    """Runs fn in a background thread and breaks out cleanly on timeout without hanging."""
    ex = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    fut = ex.submit(fn)
    try:
        return fut.result(timeout=timeout_sec)
    finally:
        ex.shutdown(wait=False, cancel_futures=True)


def fmt_inr(val):
    val = float(val or 0.0)
    if abs(val) >= 1e7:
        return f"₹{val/1e7:,.2f} Cr"
    if abs(val) >= 1e5:
        return f"₹{val/1e5:,.2f} L"
    return f"₹{val:,.2f}"


@st.cache_data(ttl=20)
def fetch_repo_json(filename):
    url = f"https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_BRANCH}/{filename}?t={int(time.time() // 20)}"
    try:
        r = requests.get(url, timeout=4)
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
    return None, "Pending"


def flatten_ohlcv(df):
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return df.dropna(subset=["Close"]) if "Close" in df.columns else df


def extract_close_df(raw, expected):
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        closes = raw["Close"] if "Close" in raw.columns.get_level_values(0) else raw
    elif "Close" in raw.columns:
        closes = raw[["Close"]].copy()
        if len(expected) == 1:
            closes.columns = [expected[0]]
    else:
        closes = raw
    if isinstance(closes, pd.Series):
        closes = closes.to_frame(name=expected[0])
    return closes.dropna(axis=1, how="all").ffill()


@st.cache_data(ttl=86400)
def load_nse_stock_list():
    if os.path.exists("EQUITY_L.csv"):
        try:
            df = pd.read_csv("EQUITY_L.csv")
            df.columns = [c.strip().upper() for c in df.columns]
            out = df[["SYMBOL", "NAME OF COMPANY"]].dropna().copy()
            out["SYMBOL"] = out["SYMBOL"].astype(str).str.strip()
            out["NAME OF COMPANY"] = out["NAME OF COMPANY"].astype(str).str.strip()
            etf_df = pd.DataFrame(FALLBACK_STOCKS[:5], columns=["SYMBOL", "NAME OF COMPANY"])
            out = pd.concat([etf_df, out], ignore_index=True).drop_duplicates(subset=["SYMBOL"])
            out["TICKER"] = out["SYMBOL"] + ".NS"
            return out, True
        except Exception:
            pass
    try:
        r = requests.get(
            "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=5,
        )
        r.raise_for_status()
        df = pd.read_csv(io.BytesIO(r.content))
        df.columns = [c.strip().upper() for c in df.columns]
        out = df[["SYMBOL", "NAME OF COMPANY"]].dropna().copy()
        out["SYMBOL"] = out["SYMBOL"].astype(str).str.strip()
        out["NAME OF COMPANY"] = out["NAME OF COMPANY"].astype(str).str.strip()
        etf_df = pd.DataFrame(FALLBACK_STOCKS[:5], columns=["SYMBOL", "NAME OF COMPANY"])
        out = pd.concat([etf_df, out], ignore_index=True).drop_duplicates(subset=["SYMBOL"])
        out["TICKER"] = out["SYMBOL"] + ".NS"
        return out, True
    except Exception:
        fb = pd.DataFrame(FALLBACK_STOCKS, columns=["SYMBOL", "NAME OF COMPANY"])
        fb["TICKER"] = fb["SYMBOL"] + ".NS"
        return fb, False


@st.cache_data(ttl=60)
def fetch_live_prices(tickers, mf_schemes):
    prices = {}
    mkt = [t for t in tickers if not t.startswith("MF:")]
    if mkt:
        try:
            raw = yf.download(mkt, period="5d", auto_adjust=True, progress=False, threads=False)
            cl = extract_close_df(raw, mkt)
            for t in mkt:
                if t in cl.columns and not cl[t].dropna().empty:
                    prices[t] = float(cl[t].dropna().iloc[-1])
        except Exception:
            pass
    for t in [x for x in tickers if x.startswith("MF:")]:
        code = (mf_schemes or {}).get(t, {}).get("code")
        if code:
            try:
                r = requests.get(f"https://api.mfapi.in/mf/{code}/latest", timeout=4)
                if r.status_code == 200 and r.json().get("data"):
                    prices[t] = float(r.json()["data"][0]["nav"])
            except Exception:
                pass
    return prices


@st.cache_data(ttl=300)
def load_ohlcv(ticker, period):
    try:
        raw = yf.download(ticker, period=period, auto_adjust=True, progress=False, threads=False)
        return flatten_ohlcv(raw)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=600)
def fetch_daily_news(query, max_items=12):
    analyzer = SentimentIntensityAnalyzer()
    articles, seen = [], set()
    rss = f"https://news.google.com/rss/search?q={urllib.parse.quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = requests.get(rss, headers={"User-Agent": "Mozilla/5.0"}, timeout=4)
        if r.status_code == 200:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:max_items]:
                title = (item.findtext("title") or "").strip()
                link = (item.findtext("link") or "").strip()
                pub = (item.findtext("pubDate") or "").strip()[:22]
                src_el = item.find("source")
                src = src_el.text.strip() if src_el is not None and src_el.text else "Google News"
                if title and title not in seen:
                    seen.add(title)
                    score = analyzer.polarity_scores(title)["compound"]
                    articles.append({
                        "title": title,
                        "link": link,
                        "source": src,
                        "published": pub,
                        "score": score,
                    })
    except Exception:
        pass
    avg = float(np.mean([a["score"] for a in articles])) if articles else 0.0
    return articles, avg


@st.cache_data(ttl=1800)
def search_indian_mutual_funds(query):
    try:
        r = requests.get("https://api.mfapi.in/mf/search", params={"q": query}, timeout=5)
        if r.status_code == 200:
            return r.json()[:30]
    except Exception:
        pass
    return []


@st.cache_data(ttl=3600)
def load_mf_history(scheme_code):
    try:
        r = requests.get(f"https://api.mfapi.in/mf/{scheme_code}", timeout=6)
        if r.status_code == 200:
            payload = r.json()
            df = pd.DataFrame(payload.get("data", []))
            if not df.empty:
                df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y", errors="coerce")
                df["nav"] = pd.to_numeric(df["nav"], errors="coerce")
                return payload.get("meta", {}), df.dropna().sort_values("date")
    except Exception:
        pass
    return {}, pd.DataFrame()


# ==============================================================================
# 3. FAST AI CHAT ENGINE (CACHED MODEL DISCOVERY + HARD TIMEOUT)
# ==============================================================================
def get_active_gemini_key():
    key = st.session_state.get("user_gemini_key", "").strip()
    if key:
        return key
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def detect_stock_in_question(question, nse_df):
    q_up = question.upper()
    ticker_found = None

    m = re.search(r"\b([A-Z0-9&-]{2,15}\.(?:NS|BO))\b", q_up)
    if m:
        ticker_found = m.group(1)

    if not ticker_found:
        tokens = re.findall(r"\b[A-Z0-9&-]{2,15}\b", q_up)
        nse_syms = set(nse_df["SYMBOL"].str.upper().tolist()) if nse_df is not None and not nse_df.empty else set()
        for tok in tokens:
            if tok in CHAT_STOPWORDS:
                continue
            if tok in COMMON_US_TICKERS:
                ticker_found = tok
                break
            if len(tok) >= 3 and tok in nse_syms:
                ticker_found = f"{tok}.NS"
                break

    if not ticker_found:
        aliases = {
            "RELIANCE": "RELIANCE.NS", "JIO": "RELIANCE.NS", "HDFC": "HDFCBANK.NS",
            "ICICI": "ICICIBANK.NS", "INFOSYS": "INFY.NS", "TATA MOTORS": "TATAMOTORS.NS",
            "TATA STEEL": "TATASTEEL.NS", "AIRTEL": "BHARTIARTL.NS", "BAJAJ FINANCE": "BAJFINANCE.NS",
            "STATE BANK": "SBIN.NS", "SBI": "SBIN.NS", "APPLE": "AAPL", "NVIDIA": "NVDA", "TESLA": "TSLA",
        }
        for name, sym in aliases.items():
            if name in q_up:
                ticker_found = sym
                break

    if not ticker_found:
        return None

    df = load_ohlcv(ticker_found, "6mo")
    if df.empty or len(df) < 10:
        return None

    c = df["Close"].astype(float)
    last_p = float(c.iloc[-1])
    prev_p = float(c.iloc[-2]) if len(c) >= 2 else last_p
    chg_1d = ((last_p - prev_p) / prev_p) * 100 if prev_p else 0.0
    p_1m = float(c.iloc[-22]) if len(c) >= 22 else float(c.iloc[0])
    chg_1m = ((last_p - p_1m) / p_1m) * 100 if p_1m else 0.0

    sma20 = float(c.rolling(20).mean().iloc[-1]) if len(c) >= 20 else last_p
    sma50 = float(c.rolling(50).mean().iloc[-1]) if len(c) >= 50 else sma20
    d = c.diff()
    gain = d.clip(lower=0).rolling(14).mean()
    loss = (-d.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
    rsi = float((100 - (100 / (1 + (gain / loss)))).iloc[-1])
    trend = "UPTREND" if sma20 > sma50 * 1.005 else ("DOWNTREND" if sma20 < sma50 * 0.995 else "SIDEWAYS")
    arts, news_sc = fetch_daily_news(f"{ticker_found.replace('.NS', '')} stock", max_items=3)

    return {
        "ticker": ticker_found,
        "currency": "₹" if ticker_found.endswith((".NS", ".BO")) else "$",
        "price": round(last_p, 2),
        "chg_1d": round(chg_1d, 2),
        "chg_1m": round(chg_1m, 2),
        "rsi_14": round(rsi, 1) if not np.isnan(rsi) else 50.0,
        "sma20": round(sma20, 2),
        "sma50": round(sma50, 2),
        "trend": trend,
        "news_score": round(news_sc, 2),
        "top_headline": arts[0]["title"] if arts else "No recent headlines",
    }


def deterministic_quant_reply(question, selected_trade, portfolio, plan, stock_snap):
    q = question.lower().strip()
    trades = (portfolio or {}).get("trades", [])
    picks = (plan or {}).get("picks", {})
    rm = (portfolio or {}).get("risk_metrics", {})
    holdings = (portfolio or {}).get("holdings", {})

    if any(p in q for p in ["what is", "what are", "explain ", "define ", "formula", "meaning of", "how does"]):
        for kw, definition in FINANCE_GLOSSARY.items():
            if kw in q and not any(w in q for w in ["my portfolio", "my risk", "this trade"]):
                return definition

    if stock_snap and not any(w in q for w in ["why did you", "exit plan", "how did you calculate"]):
        cur = stock_snap["currency"]
        rsi_v = stock_snap["rsi_14"]
        rsi_lbl = "Overbought" if rsi_v >= 70 else ("Oversold" if rsi_v <= 30 else "Neutral")
        held_qty = holdings.get(stock_snap["ticker"], 0)
        held_line = f"\n- **Your Desk Position:** Holding **{held_qty} shares**." if held_qty > 0 else "\n- **Your Desk Position:** Not currently held."
        return (
            f"### Live Quant Snapshot: **{stock_snap['ticker']}**\n"
            f"- **Latest Price:** **{cur}{stock_snap['price']:,.2f}** (1D: `{stock_snap['chg_1d']:+.2f}%` | 1M: `{stock_snap['chg_1m']:+.2f}%`)\n"
            f"- **Trend:** **{stock_snap['trend']}** (SMA20: {cur}{stock_snap['sma20']:,.2f} | SMA50: {cur}{stock_snap['sma50']:,.2f})\n"
            f"- **Momentum:** RSI(14) is **{rsi_v}** ({rsi_lbl})\n"
            f"- **News Sentiment:** `{stock_snap['news_score']:+.2f}` — *{stock_snap['top_headline']}*"
            f"{held_line}"
        )

    if any(w in q for w in ["nifty", "sensex", "market today", "vix", "bank nifty", "how is the market"]):
        idx_map = {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "BANK NIFTY": "^NSEBANK", "INDIA VIX": "^INDIAVIX", "GOLD ETF": "GOLDBEES.NS"}
        prices = fetch_live_prices(list(idx_map.values()), {})
        lines = [f"- **{name}:** {prices[sym]:,.2f}" for name, sym in idx_map.items() if sym in prices]
        if lines:
            return "### Live Indian Market Pulse\n" + "\n".join(lines)

    if any(w in q for w in ["portfolio", "balance", "profit", "loss", "p&l", "pnl", "holdings", "summary", "status", "performance"]):
        if not portfolio:
            return "Your ₹1 Crore virtual desk hasn't executed its first run yet. Trigger **Run workflow** in GitHub Actions."
        held = [k for k, v in holdings.items() if v > 0]
        live_p = fetch_live_prices(held, portfolio.get("mf_schemes", {}))
        cash = float(portfolio.get("cash", 0.0))
        h_val = sum(holdings[k] * live_p.get(k, float(portfolio.get("avg_buy", {}).get(k, 0.0))) for k in held)
        tot = cash + h_val
        start = float(portfolio.get("starting_cash", 10_000_000.0))
        pnl = tot - start
        pnl_pct = (pnl / start) * 100 if start else 0.0
        pos_lines = [
            f"- **{k}** (`{portfolio.get('asset_class', {}).get(k, 'Equity')}`): {holdings[k]} units — **{fmt_inr(holdings[k] * live_p.get(k, portfolio.get('avg_buy', {}).get(k, 0.0)))}**"
            for k in held[:10]
        ]
        return (
            f"### ₹1 Crore Virtual Desk Overview\n"
            f"- **Total Equity:** **{fmt_inr(tot)}** (P&L: `₹{pnl:+,.0f}` / `{pnl_pct:+.2f}%`)\n"
            f"- **Cash Available:** {fmt_inr(cash)} | **Total Executions:** {len(trades)}\n"
            f"- **Last Bot Run:** {portfolio.get('last_run', 'N/A')}\n\n"
            + ("**Active Holdings:**\n" + "\n".join(pos_lines) if pos_lines else "Currently 100% in virtual cash.")
        )

    if any(w in q for w in ["var", "cvar", "risk", "sharpe", "sortino", "beta", "circuit", "drawdown", "safe"]):
        if not rm:
            return "Live risk metrics will populate after your bot's first ₹1 Crore run."
        cb_txt = "ACTIVE (defensive mode)" if portfolio.get("circuit_breaker") else "ARMED & SAFE"
        return (
            f"### Institutional Risk Desk Report\n"
            f"- **95% Daily VaR:** **{fmt_inr(rm.get('var_95_inr', 0))}** ({rm.get('var_95_pct', 0)}% daily)\n"
            f"- **95% Tail CVaR:** **{fmt_inr(rm.get('cvar_95_inr', 0))}** ({rm.get('cvar_95_pct', 0)}% tail average)\n"
            f"- **Sharpe / Sortino:** `{rm.get('sharpe', 0)}` / `{rm.get('sortino', 0)}` | **Vol:** `{rm.get('ann_vol_pct', 0)}%`\n"
            f"- **Nifty Beta:** `{rm.get('beta_nifty', 0)}` | **6% Circuit Breaker:** `{cb_txt}`"
        )

    if any(w in q for w in ["mutual", "money market", "liquid", "bond", "gilt", "allocation", "diversif", "treasury"]):
        cls_map = (portfolio or {}).get("asset_class", {})
        by_cls = {}
        for k, qty in holdings.items():
            if qty > 0:
                c = cls_map.get(k, "Equity")
                by_cls[c] = by_cls.get(c, 0.0) + (qty * float(portfolio.get("avg_buy", {}).get(k, 0.0)))
        lines = [f"- **{k}:** {fmt_inr(v)}" for k, v in by_cls.items()]
        return (
            "### Multi-Asset Treasury Allocation\n"
            "- **Active Quant Equities (up to 45%):** Auto-picked NSE stocks with Quarter-Kelly sizing & VWAP timing.\n"
            "- **Indian Mutual Funds (20%):** Live AMFI NAVs (HDFC Top 100, UTI Nifty 50 Index, Parag Parikh Flexi Cap).\n"
            "- **Money Market Treasury (15% + Idle Sweep):** `LIQUIDCASE.NS` overnight TREPS/T-bill ETF.\n"
            "- **Govt Bonds (10%) & Gold/Silver (10%):** `LTGILTBEES.NS`, `GOLDBEES.NS`, `SILVERBEES.NS`.\n\n"
            + ("**Deployed Cost by Sleeve:**\n" + "\n".join(lines) if lines else "")
        )

    if any(w in q for w in ["plan", "today", "strategy", "pick", "pattern", "watchlist", "next trade"]):
        if not picks:
            return "Today's morning scan hasn't generated `daily_plan.json` yet. Trigger **Run workflow** in GitHub Actions."
        top5 = sorted(picks.items(), key=lambda x: x[1].get("composite", 0), reverse=True)[:5]
        lines = [
            f"- **{t}** (`{v.get('bias')}`): Score **{v.get('composite')}/100** | ML {v.get('ai_prob')}% | Kelly {v.get('kelly_weight')}% | Patterns: *{', '.join(v.get('patterns', []))}*"
            for t, v in top5
        ]
        return f"### Today's Top Quant Picks ({plan.get('date', 'Latest')})\n" + "\n".join(lines)

    asks_trade = any(w in q for w in ["trade", "why did you", "executed", "buy", "sell", "exit", "stop", "target", "qty", "quantity", "shares", "size"])
    if selected_trade is not None or (asks_trade and trades):
        target_tr = selected_trade or trades[-1]
        asset = target_tr.get("Asset", "Asset")
        act = target_tr.get("Action", "TRADE")
        qty = target_tr.get("Qty", 0)
        price = float(target_tr.get("Price (₹)", 0.0))
        reason = target_tr.get("Reason", "Institutional quant rule")
        p_info = picks.get(asset, {})
        stop_p = (portfolio or {}).get("stop_price", {}).get(asset)
        targ_p = (portfolio or {}).get("target_price", {}).get(asset)

        parts = [
            f"### Trade Audit: `{act}` {qty} × **{asset}** @ ₹{price:,.2f} *({fmt_inr(qty * price)})*",
            f"- **Trigger:** `{reason}`",
        ]
        if p_info:
            parts.append(
                f"- **Signals & Patterns:** Score **{p_info.get('composite')}/100** "
                f"(ML {p_info.get('ai_prob')}%, News {p_info.get('news', 0):+.2f}) | "
                f"Patterns: **{', '.join(p_info.get('patterns', []))}**"
            )
        if stop_p or targ_p:
            parts.append(f"- **Exit Plan:** Trailing Stop **₹{stop_p:,.2f}** | Target **₹{targ_p:,.2f}**")
        return "\n".join(parts)

    return (
        "Running in **Built-In Quant Mode**. I can immediately answer:\n"
        "- **Any live stock:** *\"How is RELIANCE doing?\"* or *\"Analyze NVDA\"*\n"
        "- **Your ₹1 Crore desk:** *\"Portfolio summary\"*, *\"Check VaR and risk\"*, *\"Mutual funds allocation\"*\n"
        "- **Market & concepts:** *\"How is Nifty today?\"*, *\"Today's top AI picks\"*, *\"Explain Quarter-Kelly\"*"
    )


def discover_fast_models(api_key, use_vertex):
    """Quickly discovers active Flash models on the user's key (capped to 6s)."""
    def _scan():
        client = genai.Client(vertexai=use_vertex, api_key=api_key)
        found = []
        for idx, m in enumerate(client.models.list()):
            if idx >= 60:
                break
            name = getattr(m, "name", "").replace("models/", "")
            actions = getattr(m, "supported_actions", []) or []
            if not name or "gemini" not in name.lower():
                continue
            if actions and "generateContent" not in actions:
                continue
            skip = ("image", "tts", "live", "embedding", "transcribe", "omni", "audio", "vision", "2.0", "1.5", "1.0", "robotics", "computer")
            if any(s in name.lower() for s in skip):
                continue
            found.append(name)
        flash = sorted([x for x in found if "flash" in x.lower()], reverse=True)
        other = sorted([x for x in found if "flash" not in x.lower()], reverse=True)
        return (flash + other)[:3]

    try:
        discovered = run_with_timeout(_scan, timeout_sec=6)
        if discovered:
            return discovered
    except Exception:
        pass
    return ["gemini-2.5-flash", "gemini-2.5-flash-lite"]


def call_gemini_once(api_key, use_vertex, model_id, prompt):
    def _go():
        client = genai.Client(vertexai=use_vertex, api_key=api_key)
        resp = client.models.generate_content(model=model_id, contents=prompt)
        return resp.text if resp and resp.text else None

    return run_with_timeout(_go, timeout_sec=15)


def ask_quant_ai(question, selected_trade, portfolio, plan, chat_history, nse_df):
    try:
        stock_snap = run_with_timeout(lambda: detect_stock_in_question(question, nse_df), timeout_sec=5)
    except Exception:
        stock_snap = None

    api_key = get_active_gemini_key()
    if not HAS_GENAI:
        fb = deterministic_quant_reply(question, selected_trade, portfolio, plan, stock_snap)
        return fb, "Built-In Quant Engine (Add 'google-genai' to requirements.txt)"

    if api_key:
        context_blob = {
            "current_ist_time": datetime.now(IST).strftime("%Y-%m-%d %H:%M IST"),
            "desk_last_run": (portfolio or {}).get("last_run"),
            "starting_cash_inr": (portfolio or {}).get("starting_cash", 10_000_000.0),
            "cash_inr": (portfolio or {}).get("cash"),
            "holdings": {k: v for k, v in (portfolio or {}).get("holdings", {}).items() if v > 0},
            "avg_buy": (portfolio or {}).get("avg_buy", {}),
            "asset_class": (portfolio or {}).get("asset_class", {}),
            "stop_prices": (portfolio or {}).get("stop_price", {}),
            "target_prices": (portfolio or {}).get("target_price", {}),
            "risk_metrics": (portfolio or {}).get("risk_metrics", {}),
            "circuit_breaker": (portfolio or {}).get("circuit_breaker", False),
            "recent_trades": (portfolio or {}).get("trades", [])[-12:],
            "todays_ai_picks": (plan or {}).get("picks", {}),
        }
        if selected_trade is not None:
            context_blob["user_focused_trade"] = selected_trade
        if stock_snap is not None:
            context_blob["live_stock_lookup"] = stock_snap

        recent_msgs = "\n".join(f"{m['role'].upper()}: {m['content'][:400]}" for m in chat_history[-6:])
        prompt = (
            "You are an expert Chief Investment Officer & Quantitative AI Assistant inside the user's "
            "₹1 Crore educational multi-asset virtual paper-trading platform.\n"
            "RULES:\n"
            "1. Answer the user's EXACT question directly and clearly.\n"
            "2. Do NOT lock onto a specific trade unless the user asks about it.\n"
            "3. Cite exact live numbers from LIVE DESK DATA or LIVE STOCK LOOKUP whenever relevant.\n"
            "4. Be candid: never promise guaranteed profits.\n\n"
            f"LIVE DESK DATA:\n{json.dumps(context_blob, default=str)}\n\n"
            f"CONVERSATION HISTORY:\n{recent_msgs}\n\n"
            f"USER QUESTION: {question}"
        )

        key_sig = api_key[-8:]
        route_cache = st.session_state.gemini_route_cache

        # Fast path: reuse already-verified (use_vertex, model_id) in 1 single call
        if key_sig in route_cache:
            cached_v, cached_m = route_cache[key_sig]
            try:
                text = call_gemini_once(api_key, cached_v, cached_m, prompt)
                if text:
                    return text, f"Gemini AI ({cached_m})"
            except Exception:
                route_cache.pop(key_sig, None)

        # Discovery path (runs ONCE per key, tries at most 3 models total)
        errors = []
        for use_vertex in [False, True]:
            models = discover_fast_models(api_key, use_vertex)
            for model_id in models[:2]:
                try:
                    text = call_gemini_once(api_key, use_vertex, model_id, prompt)
                    if text:
                        route_cache[key_sig] = (use_vertex, model_id)
                        return text, f"Gemini AI ({model_id})"
                except concurrent.futures.TimeoutError:
                    errors.append(f"{model_id}: timed out (15s)")
                except Exception as e:
                    errors.append(f"{model_id}: {str(e)[:90]}")

        err_summary = " | ".join(errors[:2]) or "Unknown API error"
        fb = deterministic_quant_reply(question, selected_trade, portfolio, plan, stock_snap)
        return fb, f"Built-In Fallback ({err_summary})"

    return deterministic_quant_reply(question, selected_trade, portfolio, plan, stock_snap), "Built-In Quant Engine (No API Key)"


# ==============================================================================
# 4. PAGES (ONE CLEAN PAGE PER FEATURE)
# ==============================================================================
def page_live_desk():
    h1, h2 = st.columns([3, 1])
    with h1:
        st.title("🔴 Live ₹1 Cr AI Trading Desk")
        st.caption("Multi-asset autonomous paper-trading desk synced live with GitHub Actions.")
    with h2:
        st.write("")
        live_on = st.toggle("Auto-Refresh (30s)", value=True)

    @st.fragment(run_every=30 if live_on else None)
    def live_body():
        portfolio, p_src = fetch_repo_json("portfolio.json")
        now_s = datetime.now(IST).strftime("%I:%M:%S %p IST")
        if not portfolio:
            st.info("Trigger **Run workflow** in GitHub Actions to initialize your ₹1 Crore multi-asset virtual desk.")
            return

        cb = portfolio.get("circuit_breaker", False)
        pill = '<span class="warn-pill">⚠️ CIRCUIT BREAKER ACTIVE</span>' if cb else f'<span class="live-pill">● LIVE ({p_src})</span>'
        last_run = portfolio.get("last_run", "N/A")
        st.markdown(
            f'{pill} &nbsp; <span style="color:#94a3b8;font-size:13px;">Checked: {now_s} | Last Bot Run: {last_run}</span>',
            unsafe_allow_html=True,
        )
        st.write("")

        holdings = portfolio.get("holdings", {})
        held = [k for k, q in holdings.items() if q > 0]
        live_p = fetch_live_prices(held, portfolio.get("mf_schemes", {}))

        cls_totals = {"Cash": float(portfolio.get("cash", 0.0))}
        h_val = 0.0
        for k in held:
            p = live_p.get(k, float(portfolio.get("avg_buy", {}).get(k, 0.0)))
            mv = holdings[k] * p
            h_val += mv
            cls_name = portfolio.get("asset_class", {}).get(k, "Equity")
            cls_totals[cls_name] = cls_totals.get(cls_name, 0.0) + mv

        start_c = float(portfolio.get("starting_cash", 10_000_000.0))
        total_eq = cls_totals["Cash"] + h_val
        pnl = total_eq - start_c
        pnl_pct = (pnl / start_c) * 100 if start_c else 0.0
        rm = portfolio.get("risk_metrics", {})
        trades = portfolio.get("trades", [])

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Virtual Desk Equity", fmt_inr(total_eq), f"₹{pnl:+,.0f} ({pnl_pct:+.2f}%)")
        c2.metric("95% Daily VaR", fmt_inr(rm.get("var_95_inr", 0)), f"Sharpe: {rm.get('sharpe', 0)}")
        c3.metric("Active Positions", f"{len(held)} Assets", f"Cash: {fmt_inr(cls_totals['Cash'])}")
        c4.metric("Total Executions", len(trades), f"Beta: {rm.get('beta_nifty', 0)}")

        g1, g2 = st.columns([1.2, 1.8])
        with g1:
            fig_pie = go.Figure(go.Pie(
                labels=list(cls_totals.keys()),
                values=list(cls_totals.values()),
                hole=0.55,
                marker=dict(colors=["#64748b", "#10b981", "#38bdf8", "#a78bfa", "#fbbf24", "#f472b6"]),
            ))
            fig_pie.update_layout(
                height=270,
                title="Multi-Asset Capital Split",
                paper_bgcolor="#0b1120",
                font=dict(color="#e2e8f0"),
                margin=dict(l=10, r=10, t=35, b=10),
            )
            st.plotly_chart(fig_pie, width="stretch")
        with g2:
            eq_h = portfolio.get("equity_history", [])
            if len(eq_h) >= 2:
                edf = pd.DataFrame(eq_h)
                efig = go.Figure(go.Scatter(
                    x=edf["date"],
                    y=edf["total_value"],
                    mode="lines+markers",
                    line=dict(color="#10b981", width=2.5),
                    fill="tozeroy",
                    fillcolor="rgba(16,185,129,0.12)",
                ))
                efig.update_layout(
                    height=270,
                    title="₹1 Crore Virtual Equity Curve",
                    paper_bgcolor="#0b1120",
                    plot_bgcolor="#0f172a",
                    font=dict(color="#e2e8f0"),
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(efig, width="stretch")
            else:
                st.info("Equity curve will plot automatically after 2 trading days of runs.")

        st.subheader("Active Multi-Asset Holdings")
        if not held:
            st.info("No holdings yet—trigger a workflow run in GitHub Actions.")
        else:
            for k in held:
                qty = holdings[k]
                avg_p = float(portfolio.get("avg_buy", {}).get(k, 0.0))
                cur_p = live_p.get(k, avg_p)
                mv = qty * cur_p
                pos_pnl = (cur_p - avg_p) * qty
                ret = ((cur_p - avg_p) / avg_p) * 100 if avg_p > 0 else 0.0
                cls_name = portfolio.get("asset_class", {}).get(k, "Equity")
                stop_p = portfolio.get("stop_price", {}).get(k)
                targ_p = portfolio.get("target_price", {}).get(k)
                col_hex = "#34d399" if pos_pnl >= 0 else "#fb7185"

                with st.container(border=True):
                    a1, a2, a3, a4 = st.columns([2.2, 2, 2.2, 1.3])
                    a1.markdown(f"**{k}** `{cls_name}`  \n{qty} units @ Avg ₹{avg_p:,.2f}")
                    a2.markdown(
                        f"Value: **{fmt_inr(mv)}**  \n"
                        f"<span style='color:{col_hex};font-weight:700;'>₹{pos_pnl:+,.0f} ({ret:+.2f}%)</span>",
                        unsafe_allow_html=True,
                    )
                    if stop_p and targ_p:
                        a3.markdown(f"Stop: **₹{stop_p:,.2f}** | Target: **₹{targ_p:,.2f}**")
                    else:
                        a3.markdown(f"Live Price/NAV: **₹{cur_p:,.2f}**")
                    if a4.button("Ask AI →", key=f"pos_{k}", width="stretch"):
                        idx = next((i for i in range(len(trades) - 1, -1, -1) if trades[i].get("Asset") == k), None)
                        st.session_state.selected_trade_idx = idx
                        st.switch_page(NAV_CHAT)

        st.subheader("Live Execution Feed")
        for rev_i, tr in enumerate(reversed(trades[-15:])):
            orig_i = len(trades) - 1 - rev_i
            act = tr.get("Action", "TRADE")
            if "SELL" in act.upper():
                bcls = "badge-sell"
            elif any(x in act.upper() for x in ["MF", "CORE", "MM"]):
                bcls = "badge-core"
            else:
                bcls = "badge-buy"
            tr_asset = tr.get("Asset", "")
            tr_time = tr.get("Time", "")
            tr_price = float(tr.get("Price (₹)", 0))
            tr_reason = tr.get("Reason", "")

            with st.container(border=True):
                t1, t2, t3 = st.columns([2.2, 4.5, 1.3])
                t1.markdown(
                    f'<span class="{bcls}">{act}</span> &nbsp; **{tr_asset}**  \n'
                    f'<span style="color:#94a3b8;font-size:12px;">{tr_time}</span>',
                    unsafe_allow_html=True,
                )
                t2.markdown(
                    f"**{tr.get('Qty')}** @ **₹{tr_price:,.2f}**  \n"
                    f"<span style='color:#94a3b8;font-size:13px;'>{tr_reason}</span>",
                    unsafe_allow_html=True,
                )
                if t3.button("Ask Why →", key=f"tr_{orig_i}", width="stretch"):
                    st.session_state.selected_trade_idx = orig_i
                    st.switch_page(NAV_CHAT)

    live_body()


def page_ai_chat():
    st.title("💬 Institutional AI Quant Chat")
    has_key = bool(get_active_gemini_key())
    if has_key and HAS_GENAI:
        st.caption("🟢 Connected to **Gemini AI** — ask anything (any stock, company comparisons, market trends, strategy, math, mutual funds, or your ₹1Cr trades).")
    else:
        st.caption("⚡ Running **Built-In Quant Engine**. Add a free Gemini API key below or in Streamlit Secrets for full open-ended AI chat.")
        with st.expander("🔑 Unlock Full Conversational Gemini AI (Free Key from aistudio.google.com)"):
            k_in = st.text_input("Paste Gemini API Key", type="password", value=st.session_state.user_gemini_key)
            if st.button("Activate Gemini AI"):
                st.session_state.user_gemini_key = k_in.strip()
                st.session_state.gemini_route_cache = {}
                st.rerun()

    portfolio, _ = fetch_repo_json("portfolio.json")
    plan, _ = fetch_repo_json("daily_plan.json")
    nse_df, _ = load_nse_stock_list()
    trades = (portfolio or {}).get("trades", [])

    selected_trade = None
    if trades:
        general_opt = "🌐 General / All Questions (No Trade Locked)"
        trade_opts = [
            f"#{i+1} — {t.get('Action')} {t.get('Qty')} {t.get('Asset')} @ ₹{t.get('Price (₹)', 0)} ({t.get('Time', '')})"
            for i, t in enumerate(trades)
        ]
        all_opts = [general_opt] + trade_opts
        cur_idx = st.session_state.selected_trade_idx
        def_i = (cur_idx + 1) if (cur_idx is not None and 0 <= cur_idx < len(trades)) else 0

        f_col1, f_col2 = st.columns([4, 1])
        pick_lbl = f_col1.selectbox("Optional Trade Context:", all_opts, index=def_i)
        chosen_pos = all_opts.index(pick_lbl)
        if chosen_pos == 0:
            st.session_state.selected_trade_idx = None
            selected_trade = None
        else:
            st.session_state.selected_trade_idx = chosen_pos - 1
            selected_trade = trades[chosen_pos - 1]
        with f_col2:
            st.write("")
            st.write("")
            if st.button("Reset to All", width="stretch"):
                st.session_state.selected_trade_idx = None
                st.rerun()

    q1, q2, q3, q4 = st.columns(4)
    qp = None
    if q1.button("📊 Portfolio Summary", width="stretch"):
        qp = "Give me a complete summary of my ₹1 Crore portfolio, P&L, and holdings."
    if q2.button("🇮🇳 Market & Nifty Pulse", width="stretch"):
        qp = "How is Nifty 50, Sensex, Bank Nifty, and India VIX looking today?"
    if q3.button("🛡️ VaR & Risk Report", width="stretch"):
        qp = "Give me a full institutional risk report: VaR, CVaR, Sharpe, Beta, and circuit breaker."
    if q4.button("🧠 Today's Top AI Picks", width="stretch"):
        qp = "What are today's top AI stock picks and detected chart patterns?"

    for m in st.session_state.chat_history:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    user_msg = st.chat_input("Ask ANYTHING — e.g. 'Compare Infosys and Jio', 'Explain Sharpe ratio', 'Portfolio summary'")
    final_q = qp or user_msg
    if final_q:
        st.session_state.chat_history.append({"role": "user", "content": final_q})
        with st.spinner("Thinking (max 15s)..."):
            ans, engine_lbl = ask_quant_ai(final_q, selected_trade, portfolio, plan, st.session_state.chat_history, nse_df)
        st.session_state.chat_history.append({"role": "assistant", "content": f"{ans}\n\n*— {engine_lbl}*"})
        st.rerun()

    if st.session_state.chat_history and st.button("Clear Conversation"):
        st.session_state.chat_history = []
        st.rerun()


def page_risk_lab():
    st.title("🛡️ Institutional Risk & Math Lab")
    st.caption("Bank-grade tail risk, volatility, and diversification analytics across your ₹1 Crore virtual portfolio.")
    portfolio, _ = fetch_repo_json("portfolio.json")
    if not portfolio:
        st.info("Run your GitHub Actions bot first to generate live risk analytics.")
        return

    rm = portfolio.get("risk_metrics", {})
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("95% Daily VaR", fmt_inr(rm.get("var_95_inr", 0)), f"{rm.get('var_95_pct', 0)}% daily")
    c2.metric("95% Tail CVaR", fmt_inr(rm.get("cvar_95_inr", 0)), f"{rm.get('cvar_95_pct', 0)}% tail avg")
    c3.metric("Sharpe / Sortino", f"{rm.get('sharpe', 0)} / {rm.get('sortino', 0)}", f"Vol: {rm.get('ann_vol_pct', 0)}%")
    c4.metric("Beta vs Nifty 50", f"{rm.get('beta_nifty', 0)}", "Circuit Breaker: 6% DD")

    st.markdown(
        """
        <div class="clean-card">
        <b>Formulas Actively Protecting Your ₹1 Crore Desk:</b><br>
        • <b>Quarter-Kelly Sizing:</b> <code>0.25 × (p·b − (1−p)) / b</code> prevents over-betting even when AI confidence is high.<br>
        • <b>95% VaR & CVaR:</b> Measures normal worst-day loss and extreme 5% crash tail loss.<br>
        • <b>6% Drawdown Circuit Breaker:</b> Auto-exits equities into Money Market (<code>LIQUIDCASE.NS</code>) & Gold if peak drawdown crosses 6%.
        </div>
        """,
        unsafe_allow_html=True,
    )

    held_mkt = [k for k, q in portfolio.get("holdings", {}).items() if q > 0 and not k.startswith("MF:")]
    tickers = held_mkt if len(held_mkt) >= 2 else ["LIQUIDCASE.NS", "LTGILTBEES.NS", "GOLDBEES.NS", "NIFTYBEES.NS", "RELIANCE.NS"]
    raw = yf.download(tickers, period="1y", auto_adjust=True, progress=False, threads=False)
    cl = extract_close_df(raw, tickers).dropna()
    if not cl.empty and cl.shape[1] >= 2:
        cm = cl.pct_change().dropna().corr().round(2)
        fig = go.Figure(go.Heatmap(
            z=cm.values,
            x=cm.columns,
            y=cm.index,
            colorscale="RdBu_r",
            zmin=-1,
            zmax=1,
            text=cm.values,
            texttemplate="%{text}",
        ))
        fig.update_layout(
            height=360,
            title="Multi-Asset Correlation Matrix (1Y Returns)",
            paper_bgcolor="#0b1120",
            plot_bgcolor="#0f172a",
            font=dict(color="#e2e8f0"),
            margin=dict(l=10, r=10, t=35, b=10),
        )
        st.plotly_chart(fig, width="stretch")


def page_mutual_funds_treasury():
    st.title("🏦 Mutual Funds & Money Market Treasury")
    st.caption("Live AMFI Mutual Fund explorer (10,000+ Indian schemes via MFapi.in) + Overnight Money Market & Sovereign Bonds.")

    t_prices = fetch_live_prices(["LIQUIDCASE.NS", "LTGILTBEES.NS", "GOLDBEES.NS", "SILVERBEES.NS"], {})
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Money Market (LIQUIDCASE)", f"₹{t_prices.get('LIQUIDCASE.NS', 0):,.2f}", "Overnight TREPS / T-Bills")
    m2.metric("Govt Bonds (LTGILTBEES)", f"₹{t_prices.get('LTGILTBEES.NS', 0):,.2f}", "8–13 Yr Sovereign G-Sec")
    m3.metric("Gold Hedge (GOLDBEES)", f"₹{t_prices.get('GOLDBEES.NS', 0):,.2f}", "Crisis Hedge")
    m4.metric("Silver Hedge (SILVERBEES)", f"₹{t_prices.get('SILVERBEES.NS', 0):,.2f}", "Commodity Hedge")

    st.divider()
    st.subheader("🔎 Search Any Indian Mutual Fund (Live AMFI NAV)")
    mf_q = st.text_input("Search Mutual Fund Name", value="Parag Parikh Flexi Cap Direct Growth")
    if mf_q.strip():
        matches = search_indian_mutual_funds(mf_q.strip())
        if matches:
            labels = [f"{m['schemeCode']} — {m['schemeName']}" for m in matches]
            chosen = st.selectbox("Select Scheme to Inspect NAV History", labels)
            code = chosen.split(" — ")[0]
            meta, hist = load_mf_history(code)
            if not hist.empty:
                latest_nav = float(hist["nav"].iloc[-1])
                nav_1y = float(hist[hist["date"] >= hist["date"].iloc[-1] - pd.Timedelta(days=365)]["nav"].iloc[0])
                ret_1y = ((latest_nav / nav_1y) - 1.0) * 100 if nav_1y > 0 else 0.0
                k1, k2, k3 = st.columns(3)
                k1.metric("Latest Official NAV", f"₹{latest_nav:,.2f}", f"As of {hist['date'].iloc[-1].strftime('%d %b %Y')}")
                k2.metric("1-Year Return", f"{ret_1y:+.2f}%")
                k3.metric("Category", str(meta.get("scheme_category", "N/A"))[:28])

                fig = go.Figure(go.Scatter(
                    x=hist.tail(750)["date"],
                    y=hist.tail(750)["nav"],
                    mode="lines",
                    line=dict(color="#38bdf8", width=2.2),
                    fill="tozeroy",
                    fillcolor="rgba(56,189,248,0.12)",
                ))
                fig.update_layout(
                    height=320,
                    title=meta.get("scheme_name", "NAV History"),
                    paper_bgcolor="#0b1120",
                    plot_bgcolor="#0f172a",
                    font=dict(color="#e2e8f0"),
                    margin=dict(l=10, r=10, t=35, b=10),
                )
                st.plotly_chart(fig, width="stretch")
        else:
            st.warning("No matching Mutual Funds found for that search.")


def page_strategy_patterns():
    st.title("🧠 Today's AI Strategy & Detected Patterns")
    plan, src = fetch_repo_json("daily_plan.json")
    if not plan or not plan.get("picks"):
        st.info("Trigger **Run workflow** in GitHub Actions to run today's NSE pattern & ensemble scan.")
        return
    st.success(f"Plan Date: **{plan.get('date')}** | Generated: **{plan.get('created_at')}** ({src})")
    rows = []
    for t, info in plan["picks"].items():
        rows.append({
            "Stock": t,
            "Bias": info.get("bias"),
            "Quant Score (/100)": info.get("composite"),
            "ML Up (%)": info.get("ai_prob"),
            "News": info.get("news"),
            "Quarter-Kelly (%)": info.get("kelly_weight"),
            "Patterns Caught": ", ".join(info.get("patterns", [])),
            "14D ATR (₹)": info.get("daily_atr"),
        })
    st.dataframe(pd.DataFrame(rows).sort_values("Quant Score (/100)", ascending=False), width="stretch", hide_index=True)


def page_charts():
    st.title("📈 Stock Charts & Pattern View")
    nse_df, _ = load_nse_stock_list()
    nse_df["DISPLAY"] = nse_df["SYMBOL"] + " — " + nse_df["NAME OF COMPANY"]

    c1, c2, c3, c4 = st.columns([3, 2, 1.5, 1.5])
    def_i = int(nse_df.index[nse_df["TICKER"] == st.session_state.chart_ticker][0]) if st.session_state.chart_ticker in nse_df["TICKER"].values else 0
    picked = c1.selectbox("Search NSE Stock / ETF", nse_df["DISPLAY"].tolist(), index=def_i)
    ticker = nse_df[nse_df["DISPLAY"] == picked].iloc[0]["TICKER"]
    custom = c2.text_input("Or Type Any Ticker (e.g. NVDA)").strip().upper()
    if custom:
        ticker = custom
    st.session_state.chart_ticker = ticker
    ctype = c3.selectbox("Graph Style", ["Candlestick", "Heikin-Ashi", "Line", "Area", "OHLC Bars"])
    tf = c4.selectbox("Timeframe", ["1mo", "3mo", "6mo", "1y", "2y", "5y"], index=3)

    df = load_ohlcv(ticker, tf)
    if df.empty:
        st.error(f"Could not load data for `{ticker}`.")
        return

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05, row_heights=[0.75, 0.25])
    if ctype == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                name=ticker, increasing_line_color="#10b981", decreasing_line_color="#f43f5e",
            ),
            row=1, col=1,
        )
    elif ctype == "Heikin-Ashi":
        hc = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0
        ho = np.zeros(len(df))
        ho[0] = (df["Open"].iloc[0] + df["Close"].iloc[0]) / 2.0
        for i in range(1, len(df)):
            ho[i] = (ho[i - 1] + hc.iloc[i - 1]) / 2.0
        hos = pd.Series(ho, index=df.index)
        fig.add_trace(
            go.Candlestick(
                x=df.index, open=hos,
                high=pd.concat([df["High"], hos, hc], axis=1).max(axis=1),
                low=pd.concat([df["Low"], hos, hc], axis=1).min(axis=1),
                close=hc, name="Heikin-Ashi",
            ),
            row=1, col=1,
        )
    elif ctype == "OHLC Bars":
        fig.add_trace(
            go.Ohlc(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name=ticker),
            row=1, col=1,
        )
    elif ctype == "Area":
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["Close"], mode="lines", name=ticker,
                line=dict(color="#38bdf8", width=2.2), fill="tozeroy", fillcolor="rgba(56,189,248,0.14)",
            ),
            row=1, col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(x=df.index, y=df["Close"], mode="lines", name=ticker, line=dict(color="#38bdf8", width=2.4)),
            row=1, col=1,
        )

    fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(20).mean(), name="SMA 20", line=dict(color="#fbbf24", width=1.4)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(50).mean(), name="SMA 50", line=dict(color="#a78bfa", width=1.4)), row=1, col=1)
    if "Volume" in df.columns:
        vcols = np.where(df["Close"] >= df["Open"], "rgba(16,185,129,0.45)", "rgba(244,63,94,0.45)")
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=vcols), row=2, col=1)

    fig.update_layout(
        height=520,
        paper_bgcolor="#0b1120",
        plot_bgcolor="#0f172a",
        font=dict(color="#e2e8f0"),
        xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=25, b=10),
    )
    st.plotly_chart(fig, width="stretch")


def page_news():
    st.title("📰 Daily Market & Macro News Wire")
    topic = st.segmented_control("Feed", ["India Markets", "Mutual Funds & RBI", "Global & Gold"], default="India Markets")
    q_map = {
        "India Markets": "Indian stock market Nifty Sensex NSE today",
        "Mutual Funds & RBI": "India mutual funds RBI interest rate debt bonds today",
        "Global & Gold": "global stock market Federal Reserve gold price inflation",
    }
    arts, sc = fetch_daily_news(q_map[topic], max_items=15)
    st.metric("Feed Sentiment Score", f"{sc:+.2f}", "VADER (-1 Bearish to +1 Bullish)")
    for a in arts:
        score = a["score"]
        if score >= 0.15:
            cls, lbl = "badge-buy", f"BULLISH ({score:+.2f})"
        elif score <= -0.15:
            cls, lbl = "badge-sell", f"BEARISH ({score:+.2f})"
        else:
            cls, lbl = "badge-core", f"NEUTRAL ({score:+.2f})"
        badge_html = f'<span class="{cls}">{lbl}</span>'
        card_html = (
            f'<div class="news-card">'
            f'<a href="{a["link"]}" target="_blank">{a["title"]}</a>'
            f'<div class="news-meta">{badge_html} • {a["source"]} • {a["published"]}</div>'
            f'</div>'
        )
        st.markdown(card_html, unsafe_allow_html=True)


def page_all_stocks():
    nse_df, _ = load_nse_stock_list()
    st.title(f"📋 All Listed NSE Stocks ({len(nse_df):,})")
    f1, f2 = st.columns([3, 1])
    q = f1.text_input("Search Company Name or Symbol").strip().upper()
    letter = f2.selectbox("Starting Letter", ["ALL"] + list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["0-9"])
    filt = nse_df.copy()
    if q:
        filt = filt[
            filt["SYMBOL"].str.upper().str.contains(q, na=False)
            | filt["NAME OF COMPANY"].str.upper().str.contains(q, na=False)
        ]
    if letter == "0-9":
        filt = filt[filt["SYMBOL"].str[0].str.isdigit()]
    elif letter != "ALL":
        filt = filt[filt["SYMBOL"].str.upper().str.startswith(letter)]
    st.dataframe(filt[["SYMBOL", "NAME OF COMPANY", "TICKER"]].reset_index(drop=True), width="stretch", height=580, hide_index=True)


# ==============================================================================
# 5. MULTI-PAGE NAVIGATION
# ==============================================================================
NAV_LIVE = st.Page(page_live_desk, title="Live ₹1Cr Desk", icon="🔴", url_path="live", default=True)
NAV_CHAT = st.Page(page_ai_chat, title="AI Quant Chat", icon="💬", url_path="chat")
NAV_RISK = st.Page(page_risk_lab, title="Risk & Math Lab", icon="🛡️", url_path="risk")
NAV_MF = st.Page(page_mutual_funds_treasury, title="Mutual Funds & MM", icon="🏦", url_path="treasury")
NAV_PLAN = st.Page(page_strategy_patterns, title="Strategy & Patterns", icon="🧠", url_path="plan")
NAV_CHARTS = st.Page(page_charts, title="Stock Charts", icon="📈", url_path="charts")
NAV_NEWS = st.Page(page_news, title="Daily News", icon="📰", url_path="news")
NAV_ALL = st.Page(page_all_stocks, title="All Listed Stocks", icon="📋", url_path="stocks")

pg = st.navigation(
    {
        "Institutional Desk": [NAV_LIVE, NAV_CHAT, NAV_RISK, NAV_PLAN],
        "Multi-Asset Markets": [NAV_MF, NAV_CHARTS, NAV_NEWS, NAV_ALL],
    },
    position="sidebar",
)
pg.run()
