import io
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
from sklearn.ensemble import RandomForestClassifier
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# --- PAGE CONFIG & BLOOMBERG TERMINAL THEME ---
st.set_page_config(
    page_title="Quant Terminal | Paper Trader",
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
    .news-card {
        background-color: #131822;
        border: 1px solid #232b3a;
        border-radius: 6px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .news-card a { color: #58a6ff; text-decoration: none; font-weight: 600; font-size: 15px; }
    .news-meta { color: #8b949e; font-size: 12px; margin-top: 4px; font-family: monospace; }
    .badge-bull { background: #133929; color: #3fb950; padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 11px; }
    .badge-bear { background: #3d1a1f; color: #f85149; padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 11px; }
    .badge-neut { background: #2d2614; color: #d29922; padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 11px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- FALLBACK TOP NSE STOCKS & ETFS ---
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
    ("LICI", "Life Insurance Corporation of India"),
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
    ("ULTRACEMCO", "UltraTech Cement Limited"),
    ("NTPC", "NTPC Limited"),
    ("TATAMOTORS", "Tata Motors Limited"),
    ("ONGC", "Oil & Natural Gas Corporation Limited"),
    ("ADANIENT", "Adani Enterprises Limited"),
    ("ADANIPORTS", "Adani Ports and Special Economic Zone Limited"),
    ("POWERGRID", "Power Grid Corporation of India Limited"),
    ("WIPRO", "Wipro Limited"),
    ("COALINDIA", "Coal India Limited"),
    ("JSWSTEEL", "JSW Steel Limited"),
    ("TATASTEEL", "Tata Steel Limited"),
    ("ASIANPAINT", "Asian Paints Limited"),
    ("BAJAJ-AUTO", "Bajaj Auto Limited"),
    ("TRENT", "Trent Limited"),
    ("HAL", "Hindustan Aeronautics Limited"),
    ("BEL", "Bharat Electronics Limited"),
    ("DRREDDY", "Dr. Reddy's Laboratories Limited"),
    ("CIPLA", "Cipla Limited"),
    ("TECHM", "Tech Mahindra Limited"),
    ("NESTLEIND", "Nestle India Limited"),
    ("GRASIM", "Grasim Industries Limited"),
    ("EICHERMOT", "Eicher Motors Limited"),
    ("DIVISLAB", "Divi's Laboratories Limited"),
    ("APOLLOHOSP", "Apollo Hospitals Enterprise Limited"),
    ("INDUSINDBK", "IndusInd Bank Limited"),
    ("HEROMOTOCO", "Hero MotoCorp Limited"),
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
if "portfolio" not in st.session_state:
    st.session_state.portfolio = {
        "starting_cash": 100000.0,
        "cash": 100000.0,
        "holdings": {},
        "avg_buy": {},
        "trades": [],
    }
state = st.session_state.portfolio


# --- DATA LOADERS ---
@st.cache_data(ttl=86400)
def load_nse_stock_list():
    """Fetch all NSE listed equities from NSE archives; fall back cleanly if blocked."""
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
            # Prepend popular ETFs so they are always easy to find
            etf_df = pd.DataFrame(FALLBACK_STOCKS[:5], columns=["SYMBOL", "NAME OF COMPANY"])
            out = pd.concat([etf_df, out], ignore_index=True).drop_duplicates(subset=["SYMBOL"])
            out["TICKER"] = out["SYMBOL"] + ".NS"
            return out, True
    except Exception:
        pass

    fb = pd.DataFrame(FALLBACK_STOCKS, columns=["SYMBOL", "NAME OF COMPANY"])
    fb["TICKER"] = fb["SYMBOL"] + ".NS"
    return fb, False


def flatten_ohlcv(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(how="all")


@st.cache_data(ttl=600)
def load_ticker_tape():
    syms = list(TAPE_INDICES.values())
    raw = yf.download(syms, period="5d", auto_adjust=True, progress=False, threads=False)
    closes = raw["Close"] if "Close" in raw.columns else raw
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
    raw = yf.download(ticker, period=period, auto_adjust=True, progress=False, threads=False)
    return flatten_ohlcv(raw)


@st.cache_data(ttl=900)
def load_macro_df():
    raw = yf.download(MACRO_TICKERS, period="2y", auto_adjust=True, progress=False, threads=False)
    closes = raw["Close"] if "Close" in raw.columns else raw
    return closes.dropna(axis=1, how="all").ffill()


@st.cache_data(ttl=600)
def fetch_daily_news(query, max_items=12):
    """Fetch fresh headlines from Google News RSS + Yahoo Finance fallback, scored with VADER."""
    analyzer = SentimentIntensityAnalyzer()
    articles = []
    seen = set()

    # 1. Google News India RSS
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

    # 2. Supplement with Yahoo Finance News if needed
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


# --- QUANT ML PREDICTOR ---
@st.cache_data(ttl=900)
def run_quant_model(ticker, news_score):
    df = load_ohlcv(ticker, "2y")
    if df.empty or len(df) < 80:
        return None

    macro = load_macro_df()
    price = df["Close"].dropna()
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
        if m in macro.columns:
            aligned = macro[m].reindex(price.index).ffill()
            feat[f"{m}_lag"] = aligned.shift(1) if m == "^INDIAVIX" else aligned.pct_change(5).shift(1)

    feature_cols = list(feat.columns)
    future_price = price.shift(-5)
    feat["target"] = np.where(future_price.isna(), np.nan, (future_price > price).astype(float))

    latest_X = feat[feature_cols].dropna().iloc[[-1]]
    train_data = feat.dropna(subset=feature_cols + ["target"])
    if len(train_data) < 40:
        return None

    X, y = train_data[feature_cols], train_data["target"].astype(int)
    split = int(len(X) * 0.80)

    eval_rf = RandomForestClassifier(n_estimators=150, max_depth=4, random_state=42)
    eval_rf.fit(X.iloc[:split], y.iloc[:split])
    test_acc = float(eval_rf.score(X.iloc[split:], y.iloc[split:]))

    live_rf = RandomForestClassifier(n_estimators=150, max_depth=4, random_state=42)
    live_rf.fit(X, y)
    prob_up = float(live_rf.predict_proba(latest_X)[0][list(live_rf.classes_).index(1)]) if 1 in live_rf.classes_ else 0.5

    composite = (0.70 * prob_up) + (0.30 * ((news_score + 1.0) / 2.0))
    if composite >= 0.58:
        signal = "BULLISH"
    elif composite <= 0.42:
        signal = "BEARISH"
    else:
        signal = "NEUTRAL"

    return {
        "prob_up": prob_up,
        "test_acc": test_acc,
        "rsi": float(latest_X["rsi_14"].iloc[0]),
        "composite": composite,
        "signal": signal,
        "importances": dict(zip(feature_cols, live_rf.feature_importances_)),
    }


# --- BLOOMBERG-STYLE PLOTLY CHART BUILDER ---
def build_terminal_chart(df, ticker, chart_type, overlays, show_volume, show_rsi, show_macd):
    df = df.copy()
    sub_panels = []
    if show_volume and "Volume" in df.columns:
        sub_panels.append("Volume")
    if show_rsi:
        sub_panels.append("RSI (14)")
    if show_macd:
        sub_panels.append("MACD")

    total_rows = 1 + len(sub_panels)
    if total_rows == 1:
        row_heights = [1.0]
    elif total_rows == 2:
        row_heights = [0.72, 0.28]
    elif total_rows == 3:
        row_heights = [0.58, 0.21, 0.21]
    else:
        row_heights = [0.50, 0.16, 0.17, 0.17]

    fig = make_subplots(
        rows=total_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=row_heights,
        subplot_titles=[f"{ticker} — {chart_type}"] + sub_panels,
    )

    # 1. Primary Price Series
    if chart_type == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                name=ticker, increasing_line_color="#00c805", decreasing_line_color="#ff3b30",
            ),
            row=1, col=1,
        )
    elif chart_type == "Heikin-Ashi":
        ha_close = (df["Open"] + df["High"] + df["Low"] + df["Close"]) / 4.0
        ha_open = np.zeros(len(df))
        ha_open[0] = (df["Open"].iloc[0] + df["Close"].iloc[0]) / 2.0
        for i in range(1, len(df)):
            ha_open[i] = (ha_open[i - 1] + ha_close.iloc[i - 1]) / 2.0
        ha_open_s = pd.Series(ha_open, index=df.index)
        ha_high = pd.concat([df["High"], ha_open_s, ha_close], axis=1).max(axis=1)
        ha_low = pd.concat([df["Low"], ha_open_s, ha_close], axis=1).min(axis=1)
        fig.add_trace(
            go.Candlestick(
                x=df.index, open=ha_open_s, high=ha_high, low=ha_low, close=ha_close,
                name="Heikin-Ashi", increasing_line_color="#00e5ff", decreasing_line_color="#ff5252",
            ),
            row=1, col=1,
        )
    elif chart_type == "OHLC Bars":
        fig.add_trace(
            go.Ohlc(
                x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                name=ticker, increasing_line_color="#00c805", decreasing_line_color="#ff3b30",
            ),
            row=1, col=1,
        )
    elif chart_type == "Area":
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["Close"], mode="lines", name=ticker,
                line=dict(color="#ff9800", width=2), fill="tozeroy", fillcolor="rgba(255, 152, 0, 0.14)",
            ),
            row=1, col=1,
        )
    else:  # Line
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["Close"], mode="lines", name=ticker,
                line=dict(color="#ff9800", width=2.2),
            ),
            row=1, col=1,
        )

    # 2. Overlays on Row 1
    if "SMA 20" in overlays:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(20).mean(), name="SMA 20", line=dict(color="#29b6f6", width=1.4)), row=1, col=1)
    if "SMA 50" in overlays:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].rolling(50).mean(), name="SMA 50", line=dict(color="#ab47bc", width=1.4)), row=1, col=1)
    if "EMA 20" in overlays:
        fig.add_trace(go.Scatter(x=df.index, y=df["Close"].ewm(span=20).mean(), name="EMA 20", line=dict(color="#ffee58", width=1.4, dash="dot")), row=1, col=1)
    if "Bollinger Bands" in overlays:
        mid = df["Close"].rolling(20).mean()
        std = df["Close"].rolling(20).std()
        fig.add_trace(go.Scatter(x=df.index, y=mid + 2 * std, name="BB Upper", line=dict(color="#78909c", width=1, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=mid - 2 * std, name="BB Lower", line=dict(color="#78909c", width=1, dash="dash"), fill="tonexty", fillcolor="rgba(120, 144, 156, 0.10)"), row=1, col=1)

    # 3. Sub-panels
    curr_row = 2
    if "Volume" in sub_panels:
        vol_colors = np.where(df["Close"] >= df["Open"], "rgba(0, 200, 5, 0.55)", "rgba(255, 59, 48, 0.55)")
        fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume", marker_color=vol_colors), row=curr_row, col=1)
        curr_row += 1

    if "RSI (14)" in sub_panels:
        delta = df["Close"].diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
        fig.add_trace(go.Scatter(x=df.index, y=rsi, name="RSI 14", line=dict(color="#ff9800", width=1.6)), row=curr_row, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="#ff5252", row=curr_row, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="#00c805", row=curr_row, col=1)
        curr_row += 1

    if "MACD" in sub_panels:
        macd_line = df["Close"].ewm(span=12).mean() - df["Close"].ewm(span=26).mean()
        signal_line = macd_line.ewm(span=9).mean()
        hist = macd_line - signal_line
        hist_colors = np.where(hist >= 0, "#00c805", "#ff3b30")
        fig.add_trace(go.Bar(x=df.index, y=hist, name="MACD Hist", marker_color=hist_colors), row=curr_row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=macd_line, name="MACD", line=dict(color="#29b6f6", width=1.4)), row=curr_row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=signal_line, name="Signal", line=dict(color="#ff9800", width=1.4)), row=curr_row, col=1)

    fig.update_layout(
        height=480 + (150 * len(sub_panels)),
        paper_bgcolor="#0a0c10",
        plot_bgcolor="#0e1117",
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
        st.info("No headlines found for this query right now.")
        return
    for art in articles:
        if art["score"] >= 0.15:
            badge = f'<span class="badge-bull">BULLISH ({art["score"]:+.2f})</span>'
        elif art["score"] <= -0.15:
            badge = f'<span class="badge-bear">BEARISH ({art["score"]:+.2f})</span>'
        else:
            badge = f'<span class="badge-neut">NEUTRAL ({art["score"]:+.2f})</span>'
        st.markdown(
            f"""
            <div class="news-card">
                <a href="{art['link']}" target="_blank">{art['title']}</a>
                <div class="news-meta">{badge} &nbsp;•&nbsp; {art['source']} &nbsp;•&nbsp; {art['published']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- LOAD NSE DIRECTORY ---
nse_df, loaded_full_nse = load_nse_stock_list()
nse_df["DISPLAY"] = nse_df["SYMBOL"] + " — " + nse_df["NAME OF COMPANY"]

# --- SIDEBAR CONTROLS ---
with st.sidebar:
    st.title("⚡ QUANT TERMINAL")
    st.caption("Educational Paper-Trading Portal (Delayed NSE Quotes)")

    if loaded_full_nse:
        st.success(f"NSE Directory: {len(nse_df):,} stocks loaded")
    else:
        st.info(f"Directory: {len(nse_df)} Top NSE Stocks + ETFs (Custom search enabled)")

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
    st.subheader("🛡️ Risk Settings")
    stop_loss_pct = st.slider("Stop-Loss Alert (%)", 2, 20, 8) / 100.0
    if st.button("Reset Virtual ₹1,00,000"):
        st.session_state.clear()
        st.rerun()

# --- HEADER & LIVE MARKET TICKER TAPE ---
st.title("📊 QUANT MARKET PORTAL")
tape_data = load_ticker_tape()
if tape_data:
    cols = st.columns(len(tape_data))
    for col, (lbl, val, chg) in zip(cols, tape_data):
        col.metric(lbl, f"{val:,.2f}", f"{chg:+.2f}%")

# --- MAIN NAVIGATION TABS ---
tab_chart, tab_paper, tab_news, tab_dir = st.tabs([
    "📈 Terminal & Quant AI",
    "💼 Paper Portfolio",
    "📰 Daily News Wire",
    "📋 All Listed Stocks",
])

# --- FETCH ACTIVE STOCK DATA ---
ohlcv = load_ohlcv(active_ticker, timeframe)
stock_news, stock_news_score = fetch_daily_news(f"{active_company} stock India", max_items=8)

# ==================== TAB 1: TERMINAL & QUANT AI ====================
with tab_chart:
    if ohlcv.empty:
        st.error(f"Could not load price data for `{active_ticker}`. Check the symbol (use `.NS` for NSE stocks).")
    else:
        latest_close = float(ohlcv["Close"].iloc[-1])
        prev_close = float(ohlcv["Close"].iloc[-2]) if len(ohlcv) >= 2 else latest_close
        day_chg = ((latest_close - prev_close) / prev_close) * 100 if prev_close else 0.0
        high_period = float(ohlcv["High"].max())
        low_period = float(ohlcv["Low"].min())

        quant = run_quant_model(active_ticker, stock_news_score)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(f"{active_ticker} Price", f"₹{latest_close:,.2f}", f"{day_chg:+.2f}%")
        k2.metric(f"{timeframe.upper()} High / Low", f"₹{high_period:,.2f}", f"Low: ₹{low_period:,.2f}")
        if quant:
            k3.metric("Quant AI 5-Day Signal", quant["signal"], f"Up Prob: {quant['prob_up']*100:.1f}%")
            k4.metric("Quant Composite / Test Acc", f"{quant['composite']*100:.1f} / 100", f"Test Acc: {quant['test_acc']*100:.1f}%")
        else:
            k3.metric("Quant AI Signal", "Need >80d Data")
            k4.metric("News Sentiment", f"{stock_news_score:+.2f}")

        # Main Bloomberg-style Chart
        fig = build_terminal_chart(ohlcv, active_ticker, chart_type, overlays, show_volume, show_rsi, show_macd)
        st.plotly_chart(fig, width="stretch")

        # Multi-Stock Head-to-Head Comparison Chart
        with st.expander("🔀 Compare Multiple Stocks (Normalized Base = 100)"):
            compare_choices = st.multiselect(
                "Pick stocks to compare",
                options=nse_df["TICKER"].tolist(),
                default=[t for t in [active_ticker, "NIFTYBEES.NS", "GOLDBEES.NS"] if t in nse_df["TICKER"].tolist()][:3],
            )
            if len(compare_choices) >= 2:
                comp_raw = yf.download(compare_choices, period=timeframe, auto_adjust=True, progress=False, threads=False)
                comp_close = comp_raw["Close"].ffill().dropna()
                if not comp_close.empty:
                    norm = (comp_close / comp_close.iloc[0]) * 100
                    cfig = go.Figure()
                    for col_name in norm.columns:
                        cfig.add_trace(go.Scatter(x=norm.index, y=norm[col_name], mode="lines", name=col_name))
                    cfig.update_layout(
                        height=340, paper_bgcolor="#0a0c10", plot_bgcolor="#0e1117",
                        font=dict(color="#e6edf3", family="monospace"),
                        yaxis_title="Indexed Return (Start = 100)",
                        margin=dict(l=12, r=12, t=24, b=12),
                    )
                    st.plotly_chart(cfig, width="stretch")

        # Feature Importance Breakdown
        if quant:
            with st.expander("🧠 What Factors Are Driving the Quant Model?"):
                imp_df = pd.DataFrame(
                    {"Factor": list(quant["importances"].keys()), "Weight (%)": [round(v * 100, 1) for v in quant["importances"].values()]}
                ).sort_values("Weight (%)", ascending=False)
                st.dataframe(imp_df, width="stretch", hide_index=True)

        # Quick Stock-Specific Headlines Below Chart
        st.subheader(f"📰 Latest Headlines for {active_ticker}")
        render_news_cards(stock_news[:4])


# ==================== TAB 2: PAPER PORTFOLIO ====================
with tab_paper:
    st.subheader("💼 Virtual Paper-Trading Desk (₹1,00,000 Sandbox)")
    if not ohlcv.empty:
        live_price = float(ohlcv["Close"].iloc[-1])
        c_trade1, c_trade2, c_trade3 = st.columns([2, 1, 1])
        with c_trade1:
            st.markdown(f"**Selected Asset:** `{active_ticker}` @ **₹{live_price:,.2f}**")
            max_affordable = int(state["cash"] // live_price) if live_price > 0 else 0
            qty_input = st.number_input("Quantity (Virtual Shares)", min_value=1, value=max(1, min(10, max_affordable or 1)), step=1)
        with c_trade2:
            st.write("")
            st.write("")
            if st.button("🟢 Paper BUY", type="primary", width="stretch"):
                cost = qty_input * live_price
                if state["cash"] >= cost:
                    prev_qty = state["holdings"].get(active_ticker, 0)
                    prev_avg = state["avg_buy"].get(active_ticker, 0.0)
                    state["cash"] -= cost
                    new_qty = prev_qty + qty_input
                    state["holdings"][active_ticker] = new_qty
                    state["avg_buy"][active_ticker] = ((prev_qty * prev_avg) + cost) / new_qty
                    state["trades"].append({
                        "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "Action": "BUY", "Asset": active_ticker, "Qty": qty_input, "Price (₹)": round(live_price, 2)
                    })
                    st.success(f"Bought {qty_input} virtual shares of {active_ticker} @ ₹{live_price:,.2f}")
                else:
                    st.warning("Not enough virtual cash for this order.")
        with c_trade3:
            st.write("")
            st.write("")
            if st.button("🔴 Paper SELL", width="stretch"):
                owned = state["holdings"].get(active_ticker, 0)
                if owned >= qty_input:
                    state["cash"] += qty_input * live_price
                    state["holdings"][active_ticker] = owned - qty_input
                    if state["holdings"][active_ticker] == 0:
                        state["avg_buy"][active_ticker] = 0.0
                    state["trades"].append({
                        "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "Action": "SELL", "Asset": active_ticker, "Qty": qty_input, "Price (₹)": round(live_price, 2)
                    })
                    st.success(f"Sold {qty_input} virtual shares of {active_ticker} @ ₹{live_price:,.2f}")
                else:
                    st.warning(f"You only hold {owned} virtual shares of {active_ticker}.")

    # Portfolio Valuation & Stop-Loss Check
    held_tickers = [t for t, q in state["holdings"].items() if q > 0]
    holdings_rows = []
    total_holdings_val = 0.0

    if held_tickers:
        h_raw = yf.download(held_tickers, period="5d", auto_adjust=True, progress=False, threads=False)
        h_close = h_raw["Close"] if "Close" in h_raw.columns else h_raw
        if isinstance(h_close, pd.Series):
            h_close = h_close.to_frame(name=held_tickers[0])

        for t in held_tickers:
            qty = state["holdings"][t]
            avg_p = state["avg_buy"].get(t, 0.0)
            cur_p = float(h_close[t].dropna().iloc[-1]) if t in h_close.columns and not h_close[t].dropna().empty else avg_p
            mkt_val = qty * cur_p
            total_holdings_val += mkt_val
            ret_pct = ((cur_p - avg_p) / avg_p) * 100 if avg_p > 0 else 0.0
            status = "⚠️ STOP-LOSS HIT" if ret_pct <= -(stop_loss_pct * 100) else "OK"
            holdings_rows.append({
                "Asset": t, "Qty": qty, "Avg Buy (₹)": round(avg_p, 2),
                "Current (₹)": round(cur_p, 2), "Value (₹)": round(mkt_val, 2),
                "Return (%)": f"{ret_pct:+.2f}%", "Risk Status": status,
            })

    total_val = state["cash"] + total_holdings_val
    pnl = total_val - state["starting_cash"]
    p1, p2, p3 = st.columns(3)
    p1.metric("Total Virtual Portfolio", f"₹{total_val:,.2f}", f"₹{pnl:+,.2f}")
    p2.metric("Virtual Cash Available", f"₹{state['cash']:,.2f}")
    p3.metric("Open Positions", len(held_tickers))

    if holdings_rows:
        st.subheader("Current Virtual Holdings")
        st.dataframe(pd.DataFrame(holdings_rows), width="stretch", hide_index=True)

    st.subheader("Paper Trade Log")
    if state["trades"]:
        st.dataframe(pd.DataFrame(state["trades"]), width="stretch", hide_index=True)
    else:
        st.info("No virtual trades yet. Pick any stock in the sidebar and click Paper BUY to start.")


# ==================== TAB 3: DAILY NEWS WIRE ====================
with tab_news:
    st.subheader("📰 Daily Market Headlines Wire")
    news_topic = st.radio(
        "Filter Feed",
        ["India Stock Market (Nifty / Sensex)", "Global Markets & Macro", f"Selected Stock ({active_ticker})"],
        horizontal=True,
    )
    if news_topic.startswith("India"):
        wire_articles, wire_score = fetch_daily_news("Indian stock market Nifty Sensex NSE today", max_items=15)
    elif news_topic.startswith("Global"):
        wire_articles, wire_score = fetch_daily_news("global stock market Federal Reserve RBI inflation gold", max_items=15)
    else:
        wire_articles, wire_score = stock_news, stock_news_score

    st.metric("Overall Feed Sentiment", f"{wire_score:+.2f}", "VADER Score (-1 Bearish to +1 Bullish)")
    render_news_cards(wire_articles)


# ==================== TAB 4: ALL LISTED STOCKS DIRECTORY ====================
with tab_dir:
    st.subheader("📋 NSE Listed Equities Directory")
    search_text = st.text_input("Filter by company name or symbol (e.g. TATA, BANK, PHARMA)").strip().upper()
    if search_text:
        filtered = nse_df[
            nse_df["SYMBOL"].str.upper().str.contains(search_text, na=False)
            | nse_df["NAME OF COMPANY"].str.upper().str.contains(search_text, na=False)
        ]
    else:
        filtered = nse_df

    st.caption(f"Showing {len(filtered):,} stocks. Pick any stock from the left sidebar to open its full chart and Quant AI forecast.")
    st.dataframe(filtered[["SYMBOL", "NAME OF COMPANY", "TICKER"]], width="stretch", hide_index=True)
            
