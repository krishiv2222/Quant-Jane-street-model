import io
import json
import os
import re
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

try:
    from google import genai
    HAS_GENAI = True
except ImportError:
    HAS_GENAI = False

# ==============================================================================
# 1. APP CONFIG & CONSTANTS
# ==============================================================================
st.set_page_config(page_title="₹1Cr Quant Desk", page_icon="🔴", layout="wide")

REPO_RAW_BASE = "https://raw.githubusercontent.com/krishiv2222/Quant-Jane-street-model/main"
PORTFOLIO_FILE = "portfolio.json"
PLAN_FILE = "daily_plan.json"
STARTING_CASH_DEFAULT = 10_000_000.0
IST = timezone(timedelta(hours=5, minutes=30))

POPULAR_NAME_MAP = {
    "reliance": "RELIANCE.NS", "jio": "RELIANCE.NS", "jiofin": "JIOFIN.NS",
    "infosys": "INFY.NS", "infy": "INFY.NS", "tcs": "TCS.NS",
    "hdfc": "HDFCBANK.NS", "hdfcbank": "HDFCBANK.NS", "icici": "ICICIBANK.NS",
    "sbi": "SBIN.NS", "airtel": "BHARTIARTL.NS", "bharti": "BHARTIARTL.NS",
    "itc": "ITC.NS", "l&t": "LT.NS", "larsen": "LT.NS",
    "bajaj": "BAJFINANCE.NS", "maruti": "MARUTI.NS", "tatamotors": "TATAMOTORS.NS",
    "tata motors": "TATAMOTORS.NS", "tatasteel": "TATASTEEL.NS", "wipro": "WIPRO.NS",
    "hcl": "HCLTECH.NS", "sunpharma": "SUNPHARMA.NS", "titan": "TITAN.NS",
    "axis": "AXISBANK.NS", "kotak": "KOTAKBANK.NS", "adani": "ADANIENT.NS",
    "zomato": "ZOMATO.NS", "trent": "TRENT.NS", "hal": "HAL.NS", "bel": "BEL.NS",
    "gold": "GOLDBEES.NS", "silver": "SILVERBEES.NS", "liquid": "LIQUIDCASE.NS",
    "nifty": "^NSEI", "sensex": "^BSESN", "banknifty": "^NSEBANK",
}

CORE_ASSET_CLASSES = {"Mutual Fund", "Govt Bond", "Commodity Hedge", "Money Market"}


# ==============================================================================
# 2. INDIAN CURRENCY FORMATTING & RESPONSIVE KPI CARDS (NO IPAD TRUNCATION)
# ==============================================================================
def fmt_inr(val, signed=False, decimals=0):
    try:
        if pd.isna(val):
            return "—"
        num = float(val)
    except Exception:
        return "—"
    neg = num < 0
    num = abs(num)
    fixed = f"{num:.{decimals}f}"
    int_part, dec_part = fixed.split(".") if decimals > 0 else (fixed, "")
    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        int_fmt = ",".join(reversed(groups)) + "," + last3
    else:
        int_fmt = int_part
    sign = "-" if neg else ("+" if signed and num > 0 else "")
    suffix = f".{dec_part}" if decimals > 0 else ""
    return f"{sign}₹{int_fmt}{suffix}"


def fmt_cr_lakh(val):
    try:
        num = float(val)
    except Exception:
        return ""
    sign = "-" if num < 0 else ""
    a = abs(num)
    if a >= 10_000_000:
        return f"{sign}₹{a / 10_000_000:.2f} Cr"
    if a >= 100_000:
        return f"{sign}₹{a / 100_000:.2f} L"
    return f"{sign}₹{a:,.0f}"


def pnl_color(val):
    try:
        num = float(val)
        if num > 0:
            return "#22c55e"
        if num < 0:
            return "#ef4444"
    except Exception:
        pass
    return "#f8fafc"


def fmt_ist_time(iso_str, show_ms=False):
    if not iso_str:
        return "—"
    try:
        dt = datetime.fromisoformat(str(iso_str).replace("Z", "+00:00")).astimezone(IST)
        if show_ms:
            return dt.strftime("%H:%M:%S.") + f"{dt.microsecond // 1000:03d} IST"
        return dt.strftime("%d %b %Y, %H:%M:%S IST")
    except Exception:
        return str(iso_str)


def render_kpi_grid(cards, min_width_px=210):
    items_html = []
    for c in cards:
        val_col = c.get("color", "#f8fafc")
        sub_col = c.get("sub_color", "#94a3b8")
        items_html.append(
            '<div style="background:#111827;border:1px solid #334155;border-radius:10px;padding:14px 16px;">'
            f'<div style="font-size:12px;color:#94a3b8;font-weight:600;text-transform:uppercase;'
            f'letter-spacing:0.4px;margin-bottom:6px;">{c["label"]}</div>'
            f'<div style="font-size:22px;color:{val_col};font-weight:700;line-height:1.25;'
            f'white-space:normal;word-break:break-word;">{c["value"]}</div>'
            f'<div style="font-size:13px;color:{sub_col};margin-top:6px;">{c.get("sub", "")}</div>'
            '</div>'
        )
    html = (
        f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax({min_width_px}px,1fr));'
        f'gap:12px;margin:8px 0 16px 0;">'
        + "".join(items_html)
        + "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


# ==============================================================================
# 3. SUPABASE LIVE FEED HELPERS (sb_secret_... & LEGACY KEY COMPATIBLE)
# ==============================================================================
def get_supabase_creds():
    try:
        sb_url = st.secrets.get("SUPABASE_URL", os.getenv("SUPABASE_URL", "")).strip().rstrip("/")
        sb_key = st.secrets.get("SUPABASE_KEY", os.getenv("SUPABASE_KEY", "")).strip()
    except Exception:
        sb_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
        sb_key = os.getenv("SUPABASE_KEY", "").strip()
    return sb_url, sb_key


def supabase_headers(sb_key):
    hdrs = {"apikey": sb_key, "Accept": "application/json"}
    if sb_key and not sb_key.startswith("sb_"):
        hdrs["Authorization"] = f"Bearer {sb_key}"
    return hdrs


def fetch_supabase_live(sb_url, sb_key):
    """Fetches real-time engine_state, live_positions, and tick_executions from Supabase."""
    if not sb_url or not sb_key:
        return None, [], [], "Supabase Secrets not configured."

    hdrs = supabase_headers(sb_key)
    try:
        r_state = requests.get(
            f"{sb_url}/rest/v1/engine_state",
            params={"id": "eq.desk_1cr", "select": "*"},
            headers=hdrs,
            timeout=5,
        )
        if r_state.status_code >= 400:
            return None, [], [], f"Supabase HTTP {r_state.status_code}: {r_state.text[:160]}"
        state_rows = r_state.json()
        state_row = state_rows[0] if state_rows else None

        r_pos = requests.get(
            f"{sb_url}/rest/v1/live_positions",
            params={"select": "*", "order": "active_pnl.desc"},
            headers=hdrs,
            timeout=5,
        )
        pos_rows = r_pos.json() if r_pos.status_code == 200 else []

        r_exec = requests.get(
            f"{sb_url}/rest/v1/tick_executions",
            params={"select": "*", "order": "id.desc", "limit": "50"},
            headers=hdrs,
            timeout=5,
        )
        exec_rows = r_exec.json() if r_exec.status_code == 200 else []

        return state_row, pos_rows, exec_rows, None
    except Exception as e:
        return None, [], [], str(e)


# ==============================================================================
# 4. GITHUB JSON & LIVE MARKET DATA LOADERS
# ==============================================================================
@st.cache_data(ttl=60, show_spinner=False)
def load_json_fresh(filename):
    try:
        r = requests.get(
            f"{REPO_RAW_BASE}/{filename}",
            params={"t": int(datetime.now().timestamp() // 60)},
            timeout=6,
        )
        if r.status_code == 200:
            return r.json()
    except Exception:
        pass
    if os.path.exists(filename):
        try:
            with open(filename, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


@st.cache_data(ttl=120, show_spinner=False)
def fetch_live_market_prices(tickers_tuple):
    tickers = [t for t in tickers_tuple if t and not t.startswith("MF:")]
    prices = {}
    if not tickers:
        return prices
    try:
        raw = yf.download(tickers, period="5d", auto_adjust=True, progress=False, threads=False)
        if raw is None or raw.empty:
            return prices
        if isinstance(raw.columns, pd.MultiIndex):
            closes = raw["Close"] if "Close" in raw.columns.get_level_values(0) else pd.DataFrame()
        elif "Close" in raw.columns:
            closes = raw[["Close"]].copy()
            if len(tickers) == 1:
                closes.columns = [tickers[0]]
        else:
            closes = pd.DataFrame()

        if isinstance(closes, pd.Series):
            closes = closes.to_frame(name=tickers[0])
        for t in tickers:
            if t in closes.columns:
                s = closes[t].dropna()
                if not s.empty:
                    prices[t] = float(s.iloc[-1])
    except Exception:
        pass
    return prices


@st.cache_data(ttl=900, show_spinner=False)
def fetch_live_mf_nav(code):
    if not code:
        return None
    try:
        r = requests.get(f"https://api.mfapi.in/mf/{code}/latest", timeout=6)
        if r.status_code == 200 and r.json().get("data"):
            return float(r.json()["data"][0]["nav"])
    except Exception:
        pass
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def load_all_nse_stocks():
    base_etfs = pd.DataFrame([
        {"SYMBOL": "LIQUIDCASE", "NAME OF COMPANY": "Zerodha Nifty 1D Rate Liquid ETF (Money Market)", "TICKER": "LIQUIDCASE.NS"},
        {"SYMBOL": "LTGILTBEES", "NAME OF COMPANY": "Nippon India 8-13 Yr G-Sec Long Term Gilt", "TICKER": "LTGILTBEES.NS"},
        {"SYMBOL": "NIFTYBEES", "NAME OF COMPANY": "Nippon India ETF Nifty 50 BeES", "TICKER": "NIFTYBEES.NS"},
        {"SYMBOL": "GOLDBEES", "NAME OF COMPANY": "Nippon India ETF Gold BeES", "TICKER": "GOLDBEES.NS"},
        {"SYMBOL": "SILVERBEES", "NAME OF COMPANY": "Nippon India Silver ETF", "TICKER": "SILVERBEES.NS"},
    ])
    try:
        r = requests.get(
            "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=10,
        )
        r.raise_for_status()
        df = pd.read_csv(io.BytesIO(r.content))
        df.columns = [c.strip().upper() for c in df.columns]
        if "SYMBOL" in df.columns and "NAME OF COMPANY" in df.columns:
            out = df[["SYMBOL", "NAME OF COMPANY"]].dropna().copy()
            out["SYMBOL"] = out["SYMBOL"].astype(str).str.strip()
            out["TICKER"] = out["SYMBOL"] + ".NS"
            return pd.concat([base_etfs, out], ignore_index=True).drop_duplicates(subset=["SYMBOL"])
    except Exception:
        pass
    return base_etfs


def compute_live_portfolio_snapshot(state):
    starting_cash = float(state.get("starting_cash", STARTING_CASH_DEFAULT))
    cash = float(state.get("cash", starting_cash))
    holdings = state.get("holdings", {}) or {}
    avg_buy = state.get("avg_buy", {}) or {}
    asset_class = state.get("asset_class", {}) or {}
    stop_price = state.get("stop_price", {}) or {}
    target_price = state.get("target_price", {}) or {}
    scaled_out = state.get("scaled_out", {}) or {}
    entry_strategy = state.get("entry_strategy", {}) or {}
    mf_schemes = state.get("mf_schemes", {}) or {}

    active_assets = [k for k, q in holdings.items() if float(q) > 0]
    market_prices = fetch_live_market_prices(tuple(sorted(active_assets)))

    rows = []
    for asset in active_assets:
        qty = float(holdings[asset])
        avg_p = float(avg_buy.get(asset, 0.0))
        cls_name = asset_class.get(asset, "Mutual Fund" if asset.startswith("MF:") else "Equity")

        if asset.startswith("MF:"):
            code = mf_schemes.get(asset, {}).get("code")
            live_p = fetch_live_mf_nav(code) or avg_p
            display_name = mf_schemes.get(asset, {}).get("name", asset)
        else:
            live_p = market_prices.get(asset, avg_p)
            display_name = asset

        invested = qty * avg_p
        live_val = qty * live_p
        active_pnl = live_val - invested
        active_pct = (active_pnl / invested * 100.0) if invested > 0 else 0.0
        sleeve = "Engine A — Core (40%)" if cls_name in CORE_ASSET_CLASSES else "Engine B — Active Micro (60%)"

        rows.append({
            "Asset": asset,
            "Display": display_name,
            "Sleeve": sleeve,
            "Class": cls_name,
            "Strategy": entry_strategy.get(asset, "Long-Term Core" if sleeve.startswith("Engine A") else "Active Quant"),
            "Qty": round(qty, 3) if asset.startswith("MF:") else int(round(qty)),
            "Avg Buy (₹)": round(avg_p, 2),
            "Live Price (₹)": round(live_p, 2),
            "Invested (₹)": round(invested, 2),
            "Live Value (₹)": round(live_val, 2),
            "Active Profit (₹)": round(active_pnl, 2),
            "Return (%)": round(active_pct, 2),
            "50% Booked": "Yes" if scaled_out.get(asset) else "No",
            "Stop (₹)": round(float(stop_price[asset]), 2) if asset in stop_price else np.nan,
            "Target (₹)": round(float(target_price[asset]), 2) if asset in target_price else np.nan,
        })

    df = pd.DataFrame(rows)
    total_invested = float(df["Invested (₹)"].sum()) if not df.empty else 0.0
    total_holdings_val = float(df["Live Value (₹)"].sum()) if not df.empty else 0.0
    total_active_pnl = float(df["Active Profit (₹)"].sum()) if not df.empty else 0.0
    total_active_pct = (total_active_pnl / total_invested * 100.0) if total_invested > 0 else 0.0

    total_value = cash + total_holdings_val
    total_net_pnl = total_value - starting_cash
    total_net_pct = (total_net_pnl / starting_cash * 100.0) if starting_cash > 0 else 0.0
    realized_micro_pnl = float(state.get("realized_micro_pnl", 0.0))

    eng_b_df = df[df["Sleeve"].str.startswith("Engine B")].copy() if not df.empty else pd.DataFrame()
    eng_a_df = df[df["Sleeve"].str.startswith("Engine A")].copy() if not df.empty else pd.DataFrame()

    eng_b_val = float(eng_b_df["Live Value (₹)"].sum()) if not eng_b_df.empty else 0.0
    eng_b_pnl = float(eng_b_df["Active Profit (₹)"].sum()) if not eng_b_df.empty else 0.0
    eng_a_val = float(eng_a_df["Live Value (₹)"].sum()) if not eng_a_df.empty else 0.0
    eng_a_pnl = float(eng_a_df["Active Profit (₹)"].sum()) if not eng_a_df.empty else 0.0
    mm_val = float(df.loc[df["Asset"] == "LIQUIDCASE.NS", "Live Value (₹)"].sum()) if not df.empty else 0.0

    return {
        "df": df, "eng_b_df": eng_b_df, "eng_a_df": eng_a_df,
        "starting_cash": starting_cash, "cash": cash, "mm_val": mm_val,
        "total_invested": total_invested, "total_holdings_val": total_holdings_val,
        "total_value": total_value, "total_net_pnl": total_net_pnl, "total_net_pct": total_net_pct,
        "total_active_pnl": total_active_pnl, "total_active_pct": total_active_pct,
        "realized_micro_pnl": realized_micro_pnl,
        "eng_b_val": eng_b_val, "eng_b_pnl": eng_b_pnl,
        "eng_a_val": eng_a_val, "eng_a_pnl": eng_a_pnl,
    }


def build_table_with_total(df, cols, label_col="Asset"):
    view = df.sort_values("Active Profit (₹)", ascending=False)[cols].copy()
    if "Qty" in view.columns:
        view["Qty"] = view["Qty"].apply(
            lambda q: f"{q:,.3f}".rstrip("0").rstrip(".") if isinstance(q, float) else f"{int(q):,}"
        )
    tot_inv = float(df["Invested (₹)"].sum()) if "Invested (₹)" in df.columns else 0.0
    tot_val = float(df["Live Value (₹)"].sum()) if "Live Value (₹)" in df.columns else 0.0
    tot_pnl = float(df["Active Profit (₹)"].sum()) if "Active Profit (₹)" in df.columns else 0.0
    tot_ret = (tot_pnl / tot_inv * 100.0) if tot_inv > 0 else 0.0

    total_row = {c: np.nan for c in cols}
    for c in cols:
        if c == label_col:
            total_row[c] = "TOTAL"
        elif c in ("Sleeve", "Class", "Strategy", "Qty", "50% Booked"):
            total_row[c] = ""
        elif c == "Invested (₹)":
            total_row[c] = round(tot_inv, 2)
        elif c == "Live Value (₹)":
            total_row[c] = round(tot_val, 2)
        elif c == "Active Profit (₹)":
            total_row[c] = round(tot_pnl, 2)
        elif c == "Return (%)":
            total_row[c] = round(tot_ret, 2)
    return pd.concat([view, pd.DataFrame([total_row])], ignore_index=True)


def style_pnl_dataframe(df, pnl_cols=("Active Profit (₹)", "Return (%)", "P&L (₹)"), label_col="Asset"):
    def color_val(v):
        try:
            if pd.isna(v):
                return ""
            num = float(v)
            if num > 0:
                return "color: #22c55e; font-weight: 600;"
            if num < 0:
                return "color: #ef4444; font-weight: 600;"
        except Exception:
            pass
        return ""

    def highlight_total(row):
        if label_col and label_col in row.index and str(row[label_col]) == "TOTAL":
            return ["background-color: #1e293b; font-weight: 700;"] * len(row)
        return [""] * len(row)

    try:
        styler = df.style.apply(highlight_total, axis=1)
        subset = [c for c in pnl_cols if c in df.columns]
        if subset:
            styler = styler.map(color_val, subset=subset) if hasattr(styler, "map") else styler.applymap(color_val, subset=subset)
        fmt = {}
        for c in df.columns:
            if "(₹)" in c:
                is_pnl = c in ("Active Profit (₹)", "P&L (₹)")
                fmt[c] = lambda x, s=is_pnl: fmt_inr(x, signed=s, decimals=2)
            elif "(%)" in c:
                fmt[c] = lambda x: "—" if pd.isna(x) else f"{float(x):+.2f}%"
            elif "(µs)" in c:
                fmt[c] = lambda x: "—" if pd.isna(x) else f"{float(x):.1f} µs"
        if fmt:
            styler = styler.format(fmt, na_rep="—")
        return styler
    except Exception:
        return df


# ==============================================================================
# 5. SUPABASE LIVE MILLISECOND RENDERER (AUTO-STREAMS EVERY 3 SECONDS)
# ==============================================================================
def _render_supabase_desk_body(sb_url, sb_key):
    state_row, pos_rows, exec_rows, err = fetch_supabase_live(sb_url, sb_key)
    if err:
        st.error(f"Supabase connection issue: `{err}`")
        st.info("Add `SUPABASE_URL` and `SUPABASE_KEY` (your `sb_secret_...` key) in Streamlit Cloud → Settings → Secrets.")
        return
    if not state_row:
        st.info("Connected to Supabase, waiting for `hft_engine.py` heartbeat. Run Cell 3 in Colab (or your Mumbai server) to stream live ticks.")
        return

    total_eq = float(state_row.get("total_equity", STARTING_CASH_DEFAULT))
    cash_b = float(state_row.get("cash", 0.0))
    eng_a_core = float(state_row.get("engine_a_core", 4_000_000.0))
    eng_b_active = float(state_row.get("engine_b_active", 0.0))
    open_pnl = float(state_row.get("open_pnl", 0.0))
    realized_pnl = float(state_row.get("realized_micro_pnl", 0.0))
    open_cnt = int(state_row.get("open_positions", 0))
    ticks = int(state_row.get("ticks_processed", 0))
    p50_us = float(state_row.get("p50_latency_us", 0.0))
    p99_us = float(state_row.get("p99_latency_us", 0.0))
    mode_lbl = str(state_row.get("mode", "SIMULATOR"))
    status_lbl = str(state_row.get("status", "RUNNING"))
    updated_str = fmt_ist_time(state_row.get("updated_at"))

    total_net_pnl = total_eq - STARTING_CASH_DEFAULT
    total_net_pct = (total_net_pnl / STARTING_CASH_DEFAULT) * 100.0
    eng_b_total_pnl = open_pnl + realized_pnl

    # Check if heartbeat is fresh (< 15 seconds old)
    pulse_badge = "🟢 LIVE STREAMING" if status_lbl == "RUNNING" else "🛑 CIRCUIT BREAKER"
    try:
        dt_upd = datetime.fromisoformat(str(state_row.get("updated_at", "")).replace("Z", "+00:00"))
        age_sec = (datetime.now(timezone.utc) - dt_upd.astimezone(timezone.utc)).total_seconds()
        if age_sec > 15:
            pulse_badge = f"🟡 ENGINE IDLE ({int(age_sec)}s ago)"
    except Exception:
        pass

    st.caption(
        f"**{pulse_badge}**  |  Mode: **`{mode_lbl}`**  |  Region: **`ap-south-1 (Mumbai)`**  |  "
        f"Last Heartbeat: **{updated_str}**"
    )

    # --- TOP MILLISECOND TELEMETRY & TOTAL PORTFOLIO CARDS ---
    st.subheader("⚡ Live Millisecond Portfolio & Execution Telemetry")
    render_kpi_grid([
        {
            "label": "Total Portfolio Value",
            "value": fmt_inr(total_eq),
            "sub": f"{fmt_cr_lakh(total_eq)}  •  {total_net_pct:+.2f}% vs ₹1 Cr",
            "color": "#f8fafc",
            "sub_color": pnl_color(total_net_pnl),
        },
        {
            "label": "Total Net Profit / Loss",
            "value": fmt_inr(total_net_pnl, signed=True),
            "sub": f"Open + Booked Combined ({total_net_pct:+.2f}%)",
            "color": pnl_color(total_net_pnl),
        },
        {
            "label": "Active Open Profit (Live)",
            "value": fmt_inr(open_pnl, signed=True),
            "sub": f"Across {open_cnt}/12 concurrent positions",
            "color": pnl_color(open_pnl),
        },
        {
            "label": "Booked Micro-Profit",
            "value": fmt_inr(realized_pnl, signed=True),
            "sub": "Realized 50% scale-outs & exits",
            "color": pnl_color(realized_pnl),
        },
        {
            "label": "Tick-to-Order Latency",
            "value": f"{p50_us:.1f} µs (p50)",
            "sub": f"p99: {p99_us:.1f} µs ({p99_us / 1000.0:.3f} ms)  •  {ticks:,} ticks",
            "color": "#38bdf8",
        },
        {
            "label": "40/60 Capital Split",
            "value": f"{fmt_cr_lakh(eng_b_active)} Active",
            "sub": f"Core: {fmt_cr_lakh(eng_a_core)}  •  Cash B: {fmt_cr_lakh(cash_b)}",
            "color": "#f59e0b",
        },
    ], min_width_px=215)

    # --- LIVE POSITIONS TABLE WITH TOTAL ROW ---
    st.subheader(f"📊 Live Engine B Concurrent Positions ({len(pos_rows)}/12 Active)")
    pos_df = pd.DataFrame()
    if pos_rows:
        parsed_pos = []
        for r in pos_rows:
            qty = int(float(r.get("qty", 0)))
            avg_b = float(r.get("avg_buy", 0.0))
            live_p = float(r.get("live_price", 0.0))
            inv = qty * avg_b
            lval = qty * live_p
            apnl = float(r.get("active_pnl", lval - inv))
            rpct = float(r.get("return_pct", (apnl / inv * 100.0) if inv > 0 else 0.0))
            parsed_pos.append({
                "Asset": r.get("symbol", ""),
                "Strategy": r.get("strategy", ""),
                "Qty": qty,
                "Avg Buy (₹)": avg_b,
                "Live Price (₹)": live_p,
                "Invested (₹)": round(inv, 2),
                "Live Value (₹)": round(lval, 2),
                "Active Profit (₹)": round(apnl, 2),
                "Return (%)": round(rpct, 2),
                "50% Booked": "Yes" if r.get("scaled_out") else "No",
                "Stop (₹)": float(r.get("stop_price", 0.0)),
                "Target (₹)": float(r.get("target_price", 0.0)),
            })
        pos_df = pd.DataFrame(parsed_pos)
        cols_live = [
            "Asset", "Strategy", "Qty", "Avg Buy (₹)", "Live Price (₹)",
            "Invested (₹)", "Live Value (₹)", "Active Profit (₹)", "Return (%)",
            "50% Booked", "Stop (₹)", "Target (₹)",
        ]
        tbl_live = build_table_with_total(pos_df, cols_live, label_col="Asset")
        st.dataframe(style_pnl_dataframe(tbl_live), use_container_width=True, hide_index=True)
    else:
        st.info("No open Engine B positions right now — waiting for next micro-breakout or snapback tick.")

    # --- LIVE CHARTS: ACTIVE PROFIT PER STOCK + 40/60 ALLOCATION ---
    st.divider()
    ch1, ch2 = st.columns(2)
    with ch1:
        st.subheader("📈 Active Micro-Profit by Stock (₹)")
        if not pos_df.empty:
            p_df = pos_df.sort_values("Active Profit (₹)", ascending=True).copy()
            p_df["Color"] = np.where(p_df["Active Profit (₹)"] >= 0, "#22c55e", "#ef4444")
            fig_bar = go.Figure(go.Bar(
                x=p_df["Active Profit (₹)"],
                y=p_df["Asset"],
                orientation="h",
                marker_color=p_df["Color"],
                text=[f"{fmt_inr(v, signed=True)} ({r:+.2f}%)" for v, r in zip(p_df["Active Profit (₹)"], p_df["Return (%)"])],
                textposition="auto",
            ))
            fig_bar.update_layout(
                template="plotly_dark",
                height=360,
                margin=dict(l=10, r=20, t=10, b=10),
                xaxis_title="Active Profit / Loss (₹)",
                yaxis_title="",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.caption("Profit bars appear when Engine B positions are active.")

    with ch2:
        st.subheader("🥧 Live 40/60 Capital Allocation")
        alloc_df = pd.DataFrame([
            {"Bucket": "Engine A — Locked Core (40%)", "Value": max(0.0, eng_a_core)},
            {"Bucket": "Engine B — Active Micro Trades", "Value": max(0.0, eng_b_active)},
            {"Bucket": "Engine B — Ready Cash", "Value": max(0.0, cash_b)},
        ])
        fig_pie = px.pie(
            alloc_df, names="Bucket", values="Value", hole=0.45,
            color_discrete_sequence=["#38bdf8", "#f59e0b", "#22c55e"],
            template="plotly_dark",
        )
        fig_pie.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_pie, use_container_width=True)

    # --- MILLISECOND EXECUTION AUDIT TAPE ---
    st.subheader(f"🧾 Millisecond Execution Tape (Latest {len(exec_rows)} Fills)")
    if exec_rows:
        t_rows = []
        for ex in exec_rows:
            t_rows.append({
                "Time (IST)": fmt_ist_time(ex.get("executed_at"), show_ms=True),
                "Action": ex.get("action", ""),
                "Asset": ex.get("symbol", ""),
                "Qty": int(float(ex.get("qty", 0))),
                "Price (₹)": float(ex.get("price", 0.0)),
                "P&L (₹)": float(ex.get("pnl", 0.0)),
                "Latency (µs)": float(ex.get("tick_to_order_us", 0.0)),
                "Strategy": ex.get("strategy", ""),
                "Reason": ex.get("reason", ""),
            })
        exec_df = pd.DataFrame(t_rows)
        st.dataframe(
            style_pnl_dataframe(exec_df, pnl_cols=("P&L (₹)",), label_col=None),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("Execution fills will stream here automatically.")


if hasattr(st, "fragment"):
    @st.fragment(run_every=3)
    def _render_supabase_desk_auto(sb_url, sb_key):
        _render_supabase_desk_body(sb_url, sb_key)
else:
    def _render_supabase_desk_auto(sb_url, sb_key):
        _render_supabase_desk_body(sb_url, sb_key)


# ==============================================================================
# 6. PAGE 1: LIVE ₹1Cr DESK (SUPABASE MILLISECOND + GITHUB SCHEDULED)
# ==============================================================================
def page_live_desk():
    sb_url, sb_key = get_supabase_creds()
    has_sb = bool(sb_url and sb_key)

    top_l, top_r = st.columns([3, 1])
    with top_l:
        st.title("🔴 Live ₹1Cr Dual-Engine Desk")
    with top_r:
        st.write("")
        if st.button("🔄 Refresh Now", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

    # Data Source Switcher (Auto-defaults to Supabase Millisecond when configured)
    mode_col, stream_col = st.columns([3, 1])
    feed_options = ["⚡ Millisecond Engine (Supabase Live)", "🤖 Scheduled Bot (GitHub JSON)"]
    with mode_col:
        selected_feed = st.radio(
            "Execution Feed",
            feed_options,
            index=0 if has_sb else 1,
            horizontal=True,
            label_visibility="collapsed",
        )
    with stream_col:
        auto_stream = st.toggle(
            "Auto-Stream (3s)",
            value=True,
            disabled=(selected_feed != feed_options[0] or not has_sb),
        )

    if selected_feed == feed_options[0]:
        if not has_sb:
            st.warning("Add `SUPABASE_URL` and `SUPABASE_KEY` in Streamlit Cloud → Settings → Secrets to enable Live Millisecond streaming.")
        elif auto_stream:
            _render_supabase_desk_auto(sb_url, sb_key)
        else:
            _render_supabase_desk_body(sb_url, sb_key)
        return

    # --- GITHUB ACTIONS SCHEDULED PORTFOLIO VIEW ---
    state = load_json_fresh(PORTFOLIO_FILE)
    if not state:
        st.warning("No `portfolio.json` found yet. Trigger **Run workflow** in GitHub Actions to launch your ₹1 Crore Desk.")
        return

    snap = compute_live_portfolio_snapshot(state)
    now_str = datetime.now(IST).strftime("%d %b %Y, %H:%M IST")
    last_run = state.get("last_run", "Pending")
    cb_status = "🛑 CIRCUIT BREAKER ACTIVE" if state.get("circuit_breaker") else "🟢 ACTIVE & RUNNING"
    st.caption(f"Live Mark-to-Market: **{now_str}**  |  Last Bot Run: **{last_run}**  |  Status: **{cb_status}**")

    st.subheader("💰 Total Portfolio & Active Profits")
    render_kpi_grid([
        {
            "label": "Total Portfolio Value",
            "value": fmt_inr(snap["total_value"]),
            "sub": f"{fmt_cr_lakh(snap['total_value'])}  •  {snap['total_net_pct']:+.2f}% vs ₹1 Cr",
            "color": "#f8fafc",
            "sub_color": pnl_color(snap["total_net_pnl"]),
        },
        {
            "label": "Total Net Profit / Loss",
            "value": fmt_inr(snap["total_net_pnl"], signed=True),
            "sub": f"{snap['total_net_pct']:+.2f}% total return (Open + Booked)",
            "color": pnl_color(snap["total_net_pnl"]),
        },
        {
            "label": "Active Open Profit (Live)",
            "value": fmt_inr(snap["total_active_pnl"], signed=True),
            "sub": f"{snap['total_active_pct']:+.2f}% on {fmt_cr_lakh(snap['total_invested'])} invested",
            "color": pnl_color(snap["total_active_pnl"]),
        },
        {
            "label": "Booked Micro-Profit",
            "value": fmt_inr(snap["realized_micro_pnl"], signed=True),
            "sub": "Realized profit locked into cash",
            "color": pnl_color(snap["realized_micro_pnl"]),
        },
        {
            "label": "Total Holdings Value",
            "value": fmt_inr(snap["total_holdings_val"]),
            "sub": f"{len(snap['df'])} active positions ({fmt_cr_lakh(snap['total_holdings_val'])})",
            "color": "#38bdf8",
        },
        {
            "label": "Cash + Liquid Reserve",
            "value": fmt_inr(snap["cash"] + snap["mm_val"]),
            "sub": f"Cash: {fmt_inr(snap['cash'])}  •  MM: {fmt_inr(snap['mm_val'])}",
            "color": "#e2e8f0",
        },
    ], min_width_px=215)

    eng_b_total_profit = snap["eng_b_pnl"] + snap["realized_micro_pnl"]
    eng_b_share = (snap["eng_b_val"] / snap["total_value"] * 100.0) if snap["total_value"] > 0 else 0.0
    eng_a_share = (snap["eng_a_val"] / snap["total_value"] * 100.0) if snap["total_value"] > 0 else 0.0

    st.subheader("⚡ Engine B (60% Active Micro) vs 🛡️ Engine A (40% Core)")
    render_kpi_grid([
        {
            "label": "⚡ Engine B Active Capital",
            "value": fmt_inr(snap["eng_b_val"]),
            "sub": f"{eng_b_share:.1f}% of portfolio  •  {len(snap['eng_b_df'])} open trades",
            "color": "#f59e0b",
        },
        {
            "label": "⚡ Engine B Total Micro P&L",
            "value": fmt_inr(eng_b_total_profit, signed=True),
            "sub": f"Open: {fmt_inr(snap['eng_b_pnl'], signed=True)}  •  Booked: {fmt_inr(snap['realized_micro_pnl'], signed=True)}",
            "color": pnl_color(eng_b_total_profit),
        },
        {
            "label": "🛡️ Engine A Core Capital",
            "value": fmt_inr(snap["eng_a_val"]),
            "sub": f"{eng_a_share:.1f}% of portfolio  •  {len(snap['eng_a_df'])} core assets",
            "color": "#38bdf8",
        },
        {
            "label": "🛡️ Engine A Core Active P&L",
            "value": fmt_inr(snap["eng_a_pnl"], signed=True),
            "sub": "Includes Bonds, Gold/Silver, MFs & LIQUIDCASE",
            "color": pnl_color(snap["eng_a_pnl"]),
        },
    ], min_width_px=220)

    st.subheader("📊 Live Active Profits by Position (with Totals)")
    tab_all, tab_b, tab_a = st.tabs([
        f"All Active Holdings ({len(snap['df'])})",
        f"⚡ Active Micro-Trades ({len(snap['eng_b_df'])})",
        f"🛡️ Long-Term Core ({len(snap['eng_a_df'])})",
    ])

    with tab_all:
        if snap["df"].empty:
            st.info("No active holdings yet. Trigger your bot workflow in GitHub Actions.")
        else:
            cols_all = [
                "Asset", "Sleeve", "Class", "Qty", "Avg Buy (₹)", "Live Price (₹)",
                "Invested (₹)", "Live Value (₹)", "Active Profit (₹)", "Return (%)",
            ]
            tbl_all = build_table_with_total(snap["df"], cols_all, label_col="Asset")
            st.dataframe(style_pnl_dataframe(tbl_all), use_container_width=True, hide_index=True)

    with tab_b:
        if snap["eng_b_df"].empty:
            st.info("No open Engine B micro-trades right now (idle capital earns overnight yield in LIQUIDCASE.NS).")
        else:
            cols_b = [
                "Asset", "Strategy", "Qty", "Avg Buy (₹)", "Live Price (₹)",
                "Invested (₹)", "Live Value (₹)", "Active Profit (₹)", "Return (%)",
                "50% Booked", "Stop (₹)", "Target (₹)",
            ]
            tbl_b = build_table_with_total(snap["eng_b_df"], cols_b, label_col="Asset")
            st.dataframe(style_pnl_dataframe(tbl_b), use_container_width=True, hide_index=True)

    with tab_a:
        if snap["eng_a_df"].empty:
            st.info("Engine A core allocations will appear after the next bot run.")
        else:
            core_src = snap["eng_a_df"].drop(columns=["Asset"]).rename(columns={"Display": "Asset"})
            cols_a = [
                "Asset", "Class", "Qty", "Avg Buy (₹)", "Live Price (₹)",
                "Invested (₹)", "Live Value (₹)", "Active Profit (₹)", "Return (%)",
            ]
            tbl_a = build_table_with_total(core_src, cols_a, label_col="Asset")
            st.dataframe(style_pnl_dataframe(tbl_a), use_container_width=True, hide_index=True)

    st.divider()
    ch1, ch2 = st.columns(2)
    with ch1:
        st.subheader("📈 Active Profit Contribution per Asset (₹)")
        if not snap["df"].empty:
            p_df = snap["df"].sort_values("Active Profit (₹)", ascending=True).copy()
            p_df["Color"] = np.where(p_df["Active Profit (₹)"] >= 0, "#22c55e", "#ef4444")
            fig_bar = go.Figure(go.Bar(
                x=p_df["Active Profit (₹)"],
                y=p_df["Asset"],
                orientation="h",
                marker_color=p_df["Color"],
                text=[f"{fmt_inr(v, signed=True)} ({r:+.2f}%)" for v, r in zip(p_df["Active Profit (₹)"], p_df["Return (%)"])],
                textposition="auto",
            ))
            fig_bar.update_layout(
                template="plotly_dark",
                height=360,
                margin=dict(l=10, r=20, t=10, b=10),
                xaxis_title="Active Profit / Loss (₹)",
                yaxis_title="",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        else:
            st.caption("Profit bars appear once positions are open.")

    with ch2:
        st.subheader("🥧 Portfolio Allocation Mix")
        alloc_rows = []
        if not snap["df"].empty:
            for cls_name, grp in snap["df"].groupby("Class"):
                alloc_rows.append({"Bucket": cls_name, "Value": float(grp["Live Value (₹)"].sum())})
        if snap["cash"] > 0:
            alloc_rows.append({"Bucket": "Cash", "Value": snap["cash"]})
        if alloc_rows:
            fig_pie = px.pie(
                pd.DataFrame(alloc_rows),
                names="Bucket",
                values="Value",
                hole=0.45,
                template="plotly_dark",
            )
            fig_pie.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig_pie, use_container_width=True)

    hist = state.get("equity_history", [])
    if hist:
        st.subheader("📉 Total Portfolio Equity Curve")
        hdf = pd.DataFrame(hist)
        fig_eq = go.Figure()
        fig_eq.add_trace(go.Scatter(
            x=hdf["date"], y=hdf["total_value"], mode="lines+markers",
            name="Total Equity (₹)", line=dict(color="#38bdf8", width=3),
        ))
        fig_eq.add_hline(y=snap["starting_cash"], line_dash="dash", line_color="#94a3b8", annotation_text="₹1Cr Base")
        fig_eq.update_layout(template="plotly_dark", height=280, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig_eq, use_container_width=True)

    trades = state.get("trades", [])
    st.subheader(f"🧾 Recent Trade & Profit Realization Log ({len(trades)} total)")
    if trades:
        st.dataframe(pd.DataFrame(reversed(trades[-50:])), use_container_width=True, hide_index=True)
    else:
        st.info("No trades logged yet.")


# ==============================================================================
# 7. PAGE 2: AI QUANT CHAT (READS LIVE SUPABASE MILLISECOND + GITHUB STATE)
# ==============================================================================
def extract_tickers_from_prompt(prompt):
    found = []
    lower = prompt.lower()
    for kw, ticker in POPULAR_NAME_MAP.items():
        if re.search(rf"\b{re.escape(kw)}\b", lower):
            found.append(ticker)
    for m in re.findall(r"\b[A-Z]{2,12}\.NS\b", prompt):
        found.append(m)
    return list(dict.fromkeys(found))[:4]


def fetch_quick_live_context(tickers):
    lines = []
    for t in tickers:
        try:
            df = yf.download(t, period="3mo", auto_adjust=True, progress=False, threads=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            c = df["Close"].dropna().astype(float)
            if len(c) < 15:
                continue
            last_p = float(c.iloc[-1])
            chg_1d = float((c.iloc[-1] / c.iloc[-2] - 1.0) * 100.0)
            d = c.diff()
            gain = d.clip(lower=0).rolling(14).mean()
            loss = (-d.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
            rsi = float((100.0 - (100.0 / (1.0 + (gain / loss)))).iloc[-1])
            lines.append(f"- {t}: ₹{last_p:,.2f} (1D: {chg_1d:+.2f}%, RSI-14: {rsi:.1f})")
        except Exception:
            continue
    return "\n".join(lines)


def call_gemini_chat(prompt, system_context):
    api_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", "")).strip()
    if not api_key or not HAS_GENAI:
        return "Gemini API key or `google-genai` package is missing in Streamlit Secrets.", "Unavailable"

    client = genai.Client(api_key=api_key)
    preferred = [
        st.session_state.get("gemini_cached_model"),
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ]
    candidates = [m for m in dict.fromkeys(preferred) if m]

    full_prompt = f"{system_context}\n\nUser Question:\n{prompt}"
    last_err = None
    for model_name in candidates:
        try:
            resp = client.models.generate_content(model=model_name, contents=full_prompt)
            if resp and resp.text:
                st.session_state["gemini_cached_model"] = model_name
                return resp.text, model_name
        except Exception as e:
            last_err = str(e)
            continue
    return f"Could not reach Gemini right now (`{last_err}`). Check your `GEMINI_API_KEY` quota or retry.", "Error"


def page_ai_chat():
    st.title("💬 AI Quant Chat")
    sb_url, sb_key = get_supabase_creds()
    sb_state, sb_pos, _, _ = fetch_supabase_live(sb_url, sb_key) if (sb_url and sb_key) else (None, [], [], None)
    state = load_json_fresh(PORTFOLIO_FILE)
    snap = compute_live_portfolio_snapshot(state) if state else None

    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("model"):
                st.caption(f"— Gemini AI ({msg['model']})")

    if st.session_state["chat_messages"]:
        if st.button("Clear Conversation"):
            st.session_state["chat_messages"] = []
            st.rerun()

    prompt = st.chat_input("Ask ANYTHING — e.g. 'My live millisecond profits', 'Infosys vs Reliance', 'Explain Sharpe ratio'")
    if prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        tickers = extract_tickers_from_prompt(prompt)
        live_mkt = fetch_quick_live_context(tickers) if tickers else ""

        port_ctx = ""
        if sb_state:
            sb_lines = "\n".join(
                f"- {r['symbol']} ({r['strategy']}): Qty {r['qty']} @ Avg ₹{float(r['avg_buy']):,.2f} | "
                f"Live ₹{float(r['live_price']):,.2f} | Active P&L {fmt_inr(r['active_pnl'], signed=True)} ({float(r['return_pct']):+.2f}%)"
                for r in sb_pos[:12]
            )
            port_ctx += (
                f"Live Millisecond Engine (Supabase):\n"
                f"- Total Equity: {fmt_inr(sb_state['total_equity'], decimals=2)} | "
                f"Open P&L: {fmt_inr(sb_state['open_pnl'], signed=True, decimals=2)} | "
                f"Booked Micro-Profit: {fmt_inr(sb_state['realized_micro_pnl'], signed=True, decimals=2)}\n"
                f"- Latency: p50 {float(sb_state['p50_latency_us']):.1f} µs, p99 {float(sb_state['p99_latency_us']):.1f} µs | "
                f"Ticks: {int(sb_state['ticks_processed']):,}\n"
                f"Open Micro Positions:\n{sb_lines or 'None'}\n\n"
            )
        if snap:
            port_ctx += (
                f"Scheduled Dual-Engine Desk (GitHub):\n"
                f"- Total Equity: {fmt_inr(snap['total_value'], decimals=2)} | Total Net P&L: {fmt_inr(snap['total_net_pnl'], signed=True, decimals=2)} ({snap['total_net_pct']:+.2f}%)\n"
                f"- Engine A Core: {fmt_inr(snap['eng_a_val'])} | Engine B Micro: {fmt_inr(snap['eng_b_val'])}"
            )

        sys_ctx = (
            "You are an institutional Indian quantitative analyst assistant for a ₹1 Crore virtual paper-trading desk. "
            "Be crisp, analytical, and accurate. Include live market numbers when provided and end with a brief educational disclaimer.\n\n"
            f"{port_ctx}\n\n"
            f"Live Market Data (as of {datetime.now(IST).strftime('%y-%m-%d, %H:%M IST')}):\n"
            f"{live_mkt or 'No specific NSE ticker requested.'}"
        )

        with st.chat_message("assistant"):
            with st.spinner("Analyzing live market & desk data..."):
                answer, model_used = call_gemini_chat(prompt, sys_ctx)
            st.markdown(answer)
            st.caption(f"— Gemini AI ({model_used})")

        st.session_state["chat_messages"].append({"role": "assistant", "content": answer, "model": model_used})


# ==============================================================================
# 8. PAGE 3: RISK & MATH LAB
# ==============================================================================
def page_risk_lab():
    st.title("🛡️ Institutional Risk & Math Lab")
    state = load_json_fresh(PORTFOLIO_FILE)
    rm = state.get("risk_metrics", {}) if state else {}

    if rm:
        render_kpi_grid([
            {"label": "95% Daily VaR", "value": fmt_inr(rm.get("var_95_inr", 0)), "sub": f"{rm.get('var_95_pct', 0):.2f}% daily tail risk", "color": "#f59e0b"},
            {"label": "95% Expected Shortfall (CVaR)", "value": fmt_inr(rm.get("cvar_95_inr", 0)), "sub": f"{rm.get('cvar_95_pct', 0):.2f}% tail average", "color": "#ef4444"},
            {"label": "Sharpe / Sortino", "value": f"{rm.get('sharpe', 0):.2f}", "sub": f"Sortino Ratio: {rm.get('sortino', 0):.2f}", "color": "#22c55e"},
            {"label": "Nifty 50 Beta & Vol", "value": f"{rm.get('beta_nifty', 0):.2f}β", "sub": f"Annualized Vol: {rm.get('ann_vol_pct', 0):.1f}%", "color": "#38bdf8"},
        ], min_width_px=210)
    else:
        st.info("Portfolio risk metrics populate after the bot completes a run with active market holdings.")

    st.divider()
    st.subheader("📐 Interactive Quarter-Kelly & Micro-Trade Risk Calculator")
    k1, k2, k3 = st.columns(3)
    win_p = k1.slider("Estimated Win Probability (%)", 35, 80, 56) / 100.0
    rr = k2.slider("Reward-to-Risk Ratio", 0.8, 3.5, 1.75, 0.05)
    cap = k3.number_input("Total Desk Capital (₹)", min_value=100_000, value=10_000_000, step=100_000)

    raw_kelly = max(0.0, ((win_p * rr) - (1.0 - win_p)) / rr)
    q_kelly = min(0.25 * raw_kelly, 0.08)
    render_kpi_grid([
        {"label": "Full Kelly Fraction", "value": f"{raw_kelly*100:.2f}%", "sub": "Theoretical optimal bet"},
        {"label": "Quarter-Kelly Cap (Max 8%)", "value": f"{q_kelly*100:.2f}%", "sub": "Engine B single-stock cap", "color": "#38bdf8"},
        {"label": "Suggested Position Size", "value": fmt_inr(cap * q_kelly), "sub": fmt_cr_lakh(cap * q_kelly), "color": "#22c55e"},
    ], min_width_px=210)


# ==============================================================================
# 9. PAGE 4: STRATEGY & PATTERNS
# ==============================================================================
def page_strategy_patterns():
    st.title("🧠 Today's AI Strategy & Detected Patterns")
    plan = load_json_fresh(PLAN_FILE)
    picks = plan.get("picks", {}) if plan else {}

    if not picks:
        st.info("Trigger **Run workflow** in GitHub Actions to run today's NSE pattern & ensemble scan.")
        return

    st.caption(f"Plan Date: **{plan.get('date')}**  |  Generated: **{plan.get('created_at')}**  |  Shortlisted Picks: **{len(picks)}**")
    rows = []
    for t, p in picks.items():
        rows.append({
            "Ticker": t,
            "Bias": p.get("bias", "NEUTRAL"),
            "Composite Score": float(p.get("composite", 50.0)),
            "AI Win Prob (%)": float(p.get("ai_prob", 50.0)),
            "News Sentiment": float(p.get("news", 0.0)),
            "Kelly Weight (%)": float(p.get("kelly_weight", 0.0)),
            "Daily ATR (₹)": float(p.get("daily_atr", 0.0)),
            "Patterns": ", ".join(p.get("patterns", [])),
        })
    pdf = pd.DataFrame(rows).sort_values("Composite Score", ascending=False)

    bias_filter = st.multiselect("Filter by Bias", ["BULLISH", "NEUTRAL", "BEARISH"], default=["BULLISH", "NEUTRAL", "BEARISH"])
    fdf = pdf[pdf["Bias"].isin(bias_filter)]
    st.dataframe(fdf, use_container_width=True, hide_index=True)

    fig = px.bar(
        fdf, x="Ticker", y="Composite Score", color="Bias",
        color_discrete_map={"BULLISH": "#22c55e", "NEUTRAL": "#f59e0b", "BEARISH": "#ef4444"},
        template="plotly_dark", height=320,
    )
    st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# 10. PAGE 5: MUTUAL FUNDS & MONEY MARKET
# ==============================================================================
def page_mf_mm():
    st.title("🏦 Mutual Funds & Overnight Money Market")
    state = load_json_fresh(PORTFOLIO_FILE)
    schemes = state.get("mf_schemes", {}) if state else {}

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Core Mutual Funds (Live AMFI NAV)")
        mf_rows = []
        for k, meta in schemes.items():
            nav = fetch_live_mf_nav(meta.get("code"))
            mf_rows.append({"Key": k, "Scheme Name": meta.get("name", k), "Code": meta.get("code"), "Latest NAV (₹)": nav})
        if mf_rows:
            st.dataframe(pd.DataFrame(mf_rows), use_container_width=True, hide_index=True)
        else:
            st.caption("Core AMFI schemes will populate after the bot runs.")

    with c2:
        st.subheader("Search Any Indian Mutual Fund")
        q = st.text_input("Fund Name", value="Parag Parikh Flexi Cap")
        if q.strip():
            try:
                res = requests.get("https://api.mfapi.in/mf/search", params={"q": q.strip()}, timeout=8).json()[:10]
                if res:
                    st.dataframe(pd.DataFrame(res), use_container_width=True, hide_index=True)
            except Exception as e:
                st.warning(f"MFapi lookup temporarily unavailable: {e}")

    st.divider()
    st.subheader("💵 LIQUIDCASE.NS (Overnight TREPS / Money Market ETF)")
    mm_df = yf.download("LIQUIDCASE.NS", period="6mo", auto_adjust=True, progress=False, threads=False)
    if mm_df is not None and not mm_df.empty:
        if isinstance(mm_df.columns, pd.MultiIndex):
            mm_df.columns = mm_df.columns.get_level_values(0)
        fig = px.line(mm_df.reset_index(), x="Date", y="Close", title="LIQUIDCASE.NS Growth NAV (6M)", template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# 11. PAGE 6: STOCK CHARTS
# ==============================================================================
def page_stock_charts():
    st.title("📈 Live NSE Stock Charts")
    c1, c2 = st.columns([2, 1])
    ticker = c1.text_input("NSE Ticker (include .NS)", value="RELIANCE.NS").strip().upper()
    period = c2.selectbox("Period", ["1mo", "3mo", "6mo", "1y", "2y"], index=2)

    df = yf.download(ticker, period=period, auto_adjust=True, progress=False, threads=False)
    if df is None or df.empty:
        st.warning(f"No data returned for `{ticker}`.")
        return
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna(subset=["Close"])
    df["EMA9"] = df["Close"].ewm(span=9).mean()
    df["EMA21"] = df["Close"].ewm(span=21).mean()

    fig = go.Figure(data=[
        go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="Price"),
        go.Scatter(x=df.index, y=df["EMA9"], line=dict(color="#38bdf8", width=1.5), name="EMA 9"),
        go.Scatter(x=df.index, y=df["EMA21"], line=dict(color="#f59e0b", width=1.5), name="EMA 21"),
    ])
    fig.update_layout(template="plotly_dark", height=480, xaxis_rangeslider_visible=False)
    st.plotly_chart(fig, use_container_width=True)


# ==============================================================================
# 12. PAGE 7: DAILY NEWS
# ==============================================================================
def page_daily_news():
    st.title("📰 Live Indian Market News & Sentiment")
    query = st.text_input("News Search", value="NSE Nifty Indian stock market")
    analyzer = SentimentIntensityAnalyzer()
    url = f"https://news.google.com/rss/search?q={urllib.parse.quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        root = ET.fromstring(r.content)
        for item in root.findall(".//item")[:15]:
            title = item.findtext("title") or ""
            link = item.findtext("link") or ""
            pub = item.findtext("pubDate") or ""
            score = analyzer.polarity_scores(title)["compound"]
            badge = "🟢 Bullish" if score >= 0.15 else ("🔴 Bearish" if score <= -0.15 else "⚪ Neutral")
            st.markdown(f"**{badge} ({score:+.2f})** — [{title}]({link})  \n*{pub}*")
    except Exception as e:
        st.warning(f"Could not fetch live news right now: {e}")


# ==============================================================================
# 13. PAGE 8: ALL LISTED STOCKS
# ==============================================================================
def page_all_stocks():
    df = load_all_nse_stocks()
    st.title(f"📋 All Listed NSE Stocks ({len(df):,})")
    c1, c2 = st.columns([3, 1])
    search = c1.text_input("Search Company Name or Symbol", "")
    letters = ["ALL"] + sorted(list({s[0].upper() for s in df["SYMBOL"].dropna().astype(str) if s}))
    letter = c2.selectbox("Starting Letter", letters)

    view = df.copy()
    if letter != "ALL":
        view = view[view["SYMBOL"].str.upper().str.startswith(letter)]
    if search.strip():
        q = search.strip().lower()
        view = view[
            view["SYMBOL"].str.lower().str.contains(q, na=False)
            | view["NAME OF COMPANY"].str.lower().str.contains(q, na=False)
        ]
    st.dataframe(view, use_container_width=True, hide_index=True, height=560)


# ==============================================================================
# 14. MULTI-PAGE NAVIGATION
# ==============================================================================
pg = st.navigation({
    "Institutional Desk": [
        st.Page(page_live_desk, title="Live ₹1Cr Desk", icon="🔴", url_path="live-desk", default=True),
        st.Page(page_ai_chat, title="AI Quant Chat", icon="💬", url_path="ai-chat"),
        st.Page(page_risk_lab, title="Risk & Math Lab", icon="🛡️", url_path="risk-lab"),
        st.Page(page_strategy_patterns, title="Strategy & Patterns", icon="🧠", url_path="strategy-patterns"),
    ],
    "Multi-Asset Markets": [
        st.Page(page_mf_mm, title="Mutual Funds & MM", icon="🏦", url_path="mutual-funds"),
        st.Page(page_stock_charts, title="Stock Charts", icon="📈", url_path="stock-charts"),
        st.Page(page_daily_news, title="Daily News", icon="📰", url_path="daily-news"),
        st.Page(page_all_stocks, title="All Listed Stocks", icon="📋", url_path="all-stocks"),
    ],
})
pg.run()
