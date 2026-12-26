import json
import os
import smtplib
import time
import traceback
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage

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

# ==============================================================================
# 1. DUAL-ENGINE 40/60 ARCHITECTURE (Rs 1 CRORE VIRTUAL DESK)
# ==============================================================================
SCHEMA_VERSION = "institutional_1cr_v1"
PORTFOLIO_FILE = "portfolio.json"
PLAN_FILE = "daily_plan.json"
STARTING_CASH = 10_000_000.0  # Rs 1,00,00,000 Virtual Capital

# --- ENGINE A: 40% DEFENSIVE LONG-TERM STRATEGIC CORE (Never stopped out) ---
MONEY_MARKET_TICKER = "LIQUIDCASE.NS"  # 5% locked core reserve + idle cash parking
BOND_TICKER = "LTGILTBEES.NS"          # 10% Sovereign G-Sec Bonds
HEDGE_TICKERS = {"GOLDBEES.NS": 0.07, "SILVERBEES.NS": 0.03}  # 10% Precious Metals
MUTUAL_FUND_QUERIES = [                # 15% Diversified Mutual Funds (AMFI NAV)
    ("MF:HDFC_TOP100", "HDFC Top 100 Fund - Direct Plan - Growth", 0.05),
    ("MF:NIFTY50_IDX", "UTI Nifty 50 Index Fund - Direct Plan - Growth", 0.05),
    ("MF:PARAG_FLEXI", "Parag Parikh Flexi Cap Fund - Direct Plan - Growth", 0.05),
]
TARGET_BOND_W = 0.10
CORE_LIQUID_FLOOR_W = 0.05             # Locked 5% defensive liquid anchor
INSTANT_CASH_BUFFER_W = 0.02           # Keep 2% instant cash for zero-delay orders

# --- ENGINE B: 60% ACTIVE MULTI-TRADE MICRO-PROFIT ENGINE ---
ENGINE_B_BUDGET_W = 0.60               # Full 60% allocated to concurrent active trades
MAX_OPEN_EQUITIES = 12                 # Up to 12 simultaneous active positions
MAX_SINGLE_STOCK_W = 0.08              # Max 8% per stock for parallel diversification
RISK_PER_TRADE_PCT = 0.0075            # 0.75% risk per trade (scales down in high VIX)

# Micro-Profit Harvesting & Stop Rules
MICRO_PARTIAL_TARGET_PCT = 0.0075      # Lock 50% profit at +0.75% & move stop to breakeven
MICRO_FULL_TARGET_PCT = 0.0180         # Full exit on rapid micro-scalp at +1.80%
MICRO_HARD_STOP_PCT = 0.0160           # Hard max stop-loss cap (-1.60%)
MICRO_TRAIL_PCT = 0.0055               # Tight 0.55% trailing stop once > +1.0% green
ATR_STOP_MULT = 1.8
ATR_TARGET_MULT = 3.0
ENGINE_B_CIRCUIT_DD = 0.04             # -4% Engine B drawdown pauses aggressive sleeve
PORTFOLIO_CIRCUIT_DD = 0.06            # -6% total portfolio drawdown hard de-risk
COST_RATE = 0.0012                     # 0.12% simulated intraday brokerage + STT + slippage
TOP_DAILY_PICKS = 18                   # Wide shortlist to fuel multi-trade concurrency

MACRO_TICKERS = ["^GSPC", "INR=X", "^INDIAVIX", "^NSEI"]
NSE_UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "BHARTIARTL.NS",
    "SBIN.NS", "INFY.NS", "ITC.NS", "HINDUNILVR.NS", "LT.NS", "BAJFINANCE.NS",
    "HCLTECH.NS", "MARUTI.NS", "SUNPHARMA.NS", "M&M.NS", "KOTAKBANK.NS",
    "TITAN.NS", "AXISBANK.NS", "NTPC.NS", "TATAMOTORS.NS", "ADANIENT.NS",
    "WIPRO.NS", "TATASTEEL.NS", "TRENT.NS", "HAL.NS", "BEL.NS", "DRREDDY.NS",
    "CIPLA.NS", "ASIANPAINT.NS", "ONGC.NS", "POWERGRID.NS", "JSWSTEEL.NS",
    "ULTRACEMCO.NS", "COALINDIA.NS", "BAJAJFINSV.NS", "TECHM.NS", "ADANIPORTS.NS",
    "INDUSINDBK.NS", "HINDALCO.NS", "GRASIM.NS", "SBILIFE.NS", "HDFCLIFE.NS",
    "DLF.NS", "ZOMATO.NS", "JIOFIN.NS",
]

IST = timezone(timedelta(hours=5, minutes=30))
NOW_DT = datetime.now(IST)
NOW_IST = NOW_DT.strftime("%Y-%m-%d %H:%M IST")
TODAY_STR = NOW_DT.strftime("%Y-%m-%d")


# ==============================================================================
# 2. GITHUB SUMMARY & ALERTS (NTFY IPAD PUSH + GMAIL SMTP)
# ==============================================================================
def write_step_summary(markdown_text):
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(markdown_text + "\n")
    except Exception:
        pass


def send_notifications(subject, body):
    safe_title = (
        subject.replace("₹", "INR ")
        .encode("ascii", "ignore")
        .decode("ascii")
        .strip()
        or "Quant Bot Alert"
    )
    status = []

    ntfy_topic = os.getenv("NTFY_TOPIC", "").strip().rstrip("/").split("/")[-1]
    if ntfy_topic:
        try:
            r = requests.post(
                f"https://ntfy.sh/{ntfy_topic}",
                data=body.encode("utf-8"),
                headers={"Title": safe_title, "Priority": "4"},
                timeout=8,
            )
            status.append(f"ntfy HTTP {r.status_code}")
            print(f"  [Alert] ntfy status {r.status_code}")
        except Exception as e:
            status.append(f"ntfy error: {e}")
            print(f"  [Alert Warning] ntfy failed: {e}")
    else:
        status.append("ntfy not configured")

    sender = os.getenv("EMAIL_SENDER", "").strip()
    pwd = os.getenv("EMAIL_PASSWORD", "").strip()
    receiver = os.getenv("EMAIL_RECEIVER", "").strip() or sender
    if sender and pwd and receiver:
        try:
            msg = EmailMessage()
            msg["Subject"] = safe_title
            msg["From"] = sender
            msg["To"] = receiver
            msg.set_content(body)
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as smtp:
                smtp.login(sender, pwd)
                smtp.send_message(msg)
            status.append("email sent")
            print("  [Alert] Email sent.")
        except Exception as e:
            status.append(f"email error: {e}")
            print(f"  [Alert Warning] Email failed: {e}")

    return ", ".join(status)


# ==============================================================================
# 3. STATE, MUTUAL FUNDS (MFAPI.IN), & MARKET DATA HELPERS
# ==============================================================================
def load_portfolio():
    if os.path.exists(PORTFOLIO_FILE):
        try:
            with open(PORTFOLIO_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("schema_version") == SCHEMA_VERSION:
                for k, v in [
                    ("asset_class", {}),
                    ("peak_price", {}),
                    ("stop_price", {}),
                    ("target_price", {}),
                    ("scaled_out", {}),
                    ("entry_strategy", {}),
                    ("equity_history", []),
                    ("risk_metrics", {}),
                    ("peak_portfolio_value", STARTING_CASH),
                    ("engine_b_peak_pnl", 0.0),
                    ("realized_micro_pnl", 0.0),
                    ("circuit_breaker", False),
                    ("mf_schemes", {}),
                    ("last_daily_summary_date", ""),
                ]:
                    data.setdefault(k, v)
                return data
        except Exception:
            pass
    return {
        "schema_version": SCHEMA_VERSION,
        "starting_cash": STARTING_CASH,
        "cash": STARTING_CASH,
        "holdings": {},
        "avg_buy": {},
        "asset_class": {},
        "peak_price": {},
        "stop_price": {},
        "target_price": {},
        "scaled_out": {},
        "entry_strategy": {},
        "mf_schemes": {},
        "trades": [],
        "equity_history": [],
        "latest_signals": {},
        "risk_metrics": {},
        "peak_portfolio_value": STARTING_CASH,
        "engine_b_peak_pnl": 0.0,
        "realized_micro_pnl": 0.0,
        "circuit_breaker": False,
        "last_daily_summary_date": "",
        "last_run": None,
    }


def fetch_mf_nav(mf_key, query_name, saved_schemes):
    code = saved_schemes.get(mf_key, {}).get("code")
    full_name = saved_schemes.get(mf_key, {}).get("name", query_name)
    try:
        if not code:
            r = requests.get("https://api.mfapi.in/mf/search", params={"q": query_name}, timeout=8)
            if r.status_code == 200 and r.json():
                best = r.json()[0]
                code = str(best["schemeCode"])
                full_name = best["schemeName"]
                saved_schemes[mf_key] = {"code": code, "name": full_name}
        if code:
            r2 = requests.get(f"https://api.mfapi.in/mf/{code}/latest", timeout=8)
            if r2.status_code == 200 and r2.json().get("data"):
                return float(r2.json()["data"][0]["nav"]), full_name, code
    except Exception as e:
        print(f"  [MF Warning] {mf_key}: {e}")
    return None, full_name, code


def extract_field(raw, field, tickers):
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if field in raw.columns.get_level_values(0):
            out = raw[field].copy()
        else:
            return pd.DataFrame()
    elif field in raw.columns:
        out = raw[[field]].copy()
        if len(tickers) == 1:
            out.columns = [tickers[0]]
    else:
        return pd.DataFrame()
    if isinstance(out, pd.Series):
        out = out.to_frame(name=tickers[0])
    out = out.loc[:, ~out.columns.duplicated()]
    return out.dropna(axis=1, how="all").ffill()


def download_in_chunks(tickers, period="2y", chunk_size=20):
    frames = {"Close": [], "Open": [], "High": [], "Low": [], "Volume": []}
    for i in range(0, len(tickers), chunk_size):
        batch = tickers[i : i + chunk_size]
        try:
            raw = yf.download(batch, period=period, auto_adjust=True, progress=False, threads=False)
            for field in frames:
                df = extract_field(raw, field, batch)
                if not df.empty:
                    frames[field].append(df)
        except Exception as e:
            print(f"  [Download Warning] batch {i}: {e}")
        time.sleep(0.4)

    merged = {}
    for field, parts in frames.items():
        if parts:
            cat = pd.concat(parts, axis=1)
            cat = cat.loc[:, ~cat.columns.duplicated()].sort_index().ffill()
            merged[field] = cat
        else:
            merged[field] = pd.DataFrame()
    return merged


def get_news_sentiment(ticker):
    analyzer = SentimentIntensityAnalyzer()
    q = f"{ticker.replace('.NS', '')} NSE stock India"
    scores = []
    rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=5)
        if r.status_code == 200:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:5]:
                t = (item.findtext("title") or "").strip()
                if t:
                    scores.append(analyzer.polarity_scores(t)["compound"])
    except Exception:
        pass
    return float(np.mean(scores)) if scores else 0.0


def get_market_regime():
    """Detects Stress / Crash / Normal regime using India VIX and Nifty 50 1-day move."""
    vix = 14.0
    nifty_1d = 0.0
    try:
        raw = yf.download(["^INDIAVIX", "^NSEI"], period="5d", auto_adjust=True, progress=False, threads=False)
        closes = extract_field(raw, "Close", ["^INDIAVIX", "^NSEI"])
        if "^INDIAVIX" in closes.columns and not closes["^INDIAVIX"].dropna().empty:
            vix = float(closes["^INDIAVIX"].dropna().iloc[-1])
        if "^NSEI" in closes.columns and len(closes["^NSEI"].dropna()) >= 2:
            n_s = closes["^NSEI"].dropna()
            nifty_1d = float(n_s.iloc[-1] / n_s.iloc[-2] - 1.0)
    except Exception:
        pass

    if vix >= 22.0 or nifty_1d <= -0.015:
        return {"regime": "HIGH_VOL_CRASH", "vix": round(vix, 2), "nifty_1d_pct": round(nifty_1d * 100, 2), "size_mult": 0.50}
    if vix >= 17.5 or nifty_1d <= -0.007:
        return {"regime": "CAUTIOUS", "vix": round(vix, 2), "nifty_1d_pct": round(nifty_1d * 100, 2), "size_mult": 0.75}
    return {"regime": "RISK_ON", "vix": round(vix, 2), "nifty_1d_pct": round(nifty_1d * 100, 2), "size_mult": 1.00}


# ==============================================================================
# 4. PATTERN RECOGNITION, ML ENSEMBLE & QUARTER-KELLY SIZING
# ==============================================================================
def detect_patterns(open_s, high_s, low_s, close_s):
    patterns = []
    if len(close_s) < 55:
        return patterns, 0.0

    c0, c1 = float(close_s.iloc[-1]), float(close_s.iloc[-2])
    o0, o1 = float(open_s.iloc[-1]), float(open_s.iloc[-2])
    h0, l0 = float(high_s.iloc[-1]), float(low_s.iloc[-1])
    bonus = 0.0

    if c1 < o1 and c0 > o0 and o0 <= c1 and c0 >= o1:
        patterns.append("Bullish Engulfing")
        bonus += 0.04
    elif c1 > o1 and c0 < o0 and o0 >= c1 and c0 <= o1:
        patterns.append("Bearish Engulfing")
        bonus -= 0.04

    body = abs(c0 - o0)
    lower_wick = min(c0, o0) - l0
    if (h0 - l0) > 0 and lower_wick > (2.0 * max(body, 1e-6)):
        patterns.append("Hammer Reversal")
        bonus += 0.03

    hi20 = float(high_s.iloc[-21:-1].max())
    lo20 = float(low_s.iloc[-21:-1].min())
    if c0 >= hi20:
        patterns.append("20D Donchian Breakout")
        bonus += 0.05
    elif c0 <= lo20:
        patterns.append("20D Breakdown")
        bonus -= 0.05

    ma20 = close_s.rolling(20).mean()
    sd20 = close_s.rolling(20).std()
    bw = (4 * sd20) / ma20.replace(0, np.nan)
    if pd.notna(bw.iloc[-1]) and bw.iloc[-1] <= bw.tail(60).quantile(0.20):
        patterns.append("Bollinger Squeeze")
        bonus += 0.03

    sd_last = float(sd20.iloc[-1]) if pd.notna(sd20.iloc[-1]) else 0.0
    if sd_last > 0:
        z = (c0 - float(ma20.iloc[-1])) / sd_last
        if z <= -1.7:
            patterns.append(f"Oversold Z-Score ({z:.1f})")
            bonus += 0.04
        elif z >= 2.2:
            patterns.append(f"Stretched Z-Score ({z:+.1f})")
            bonus -= 0.03

    sma20_v = float(ma20.iloc[-1])
    sma50_v = float(close_s.rolling(50).mean().iloc[-1])
    if sma20_v > sma50_v * 1.01:
        patterns.append("Golden Trend")
        bonus += 0.02
    elif sma20_v < sma50_v * 0.99:
        patterns.append("Bearish Trend")
        bonus -= 0.02

    return patterns, bonus


def quarter_kelly_weight(win_prob, reward_risk_ratio=1.67):
    q = 1.0 - win_prob
    raw_kelly = ((win_prob * reward_risk_ratio) - q) / reward_risk_ratio
    if raw_kelly <= 0:
        return 0.035  # Baseline micro-probe weight for active setups
    return float(min(max(0.25 * raw_kelly, 0.035), MAX_SINGLE_STOCK_W))


def make_boost():
    if HAS_XGB:
        return XGBClassifier(
            n_estimators=90, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42,
        )
    return GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)


def prob_one(model, X_row):
    cls = list(model.classes_)
    return float(model.predict_proba(X_row)[0][cls.index(1)]) if 1 in cls else 0.0


# ==============================================================================
# 5. STAGE 1: STRATEGY & PATTERN SCANNER (CREATES daily_plan.json)
# ==============================================================================
def build_daily_strategy_plan():
    print(f"=== STAGE 1: Dual-Engine Universe & ML Scan ({NOW_IST}) ===")
    data = download_in_chunks(NSE_UNIVERSE + MACRO_TICKERS, period="2y", chunk_size=20)
    close_df, open_df, high_df, low_df, vol_df = (
        data["Close"], data["Open"], data["High"], data["Low"], data["Volume"]
    )

    # Rank universe by BOTH momentum breakouts AND oversold mean-reversion volatility
    candidates = []
    for t in NSE_UNIVERSE:
        if t not in close_df.columns:
            continue
        s = close_df[t].dropna()
        if len(s) < 60 or float(s.iloc[-1]) < 50:
            continue
        v = vol_df[t].dropna() if t in vol_df.columns else pd.Series([1.0])
        avg_v = float(v.tail(20).mean()) if len(v) >= 5 else 1.0
        ret5 = float(s.iloc[-1] / s.iloc[-6] - 1.0)
        ret20 = float(s.iloc[-1] / s.iloc[-21] - 1.0)
        vol_edge = float(s.pct_change().tail(14).std() * 100)  # Volatility fuels micro-profits
        v_surge = min(float(v.iloc[-1] / avg_v), 3.0) if avg_v > 0 else 1.0
        score = (abs(ret5) * 35) + (ret20 * 25) + (vol_edge * 8) + (v_surge * 2.0)
        candidates.append({"ticker": t, "score": score})

    shortlist = (
        pd.DataFrame(candidates).sort_values("score", ascending=False).head(TOP_DAILY_PICKS)["ticker"].tolist()
        if candidates else NSE_UNIVERSE[:TOP_DAILY_PICKS]
    )

    macro_cols = [m for m in MACRO_TICKERS if m in close_df.columns]
    macro_df = close_df[macro_cols] if macro_cols else pd.DataFrame()

    picks = {}
    for t in shortlist:
        try:
            if t not in close_df.columns:
                continue
            price = close_df[t].dropna()
            if len(price) < 80:
                continue

            o_s = open_df[t].reindex(price.index).ffill().bfill() if t in open_df.columns else price
            h_s = high_df[t].reindex(price.index).ffill().bfill() if t in high_df.columns else price
            l_s = low_df[t].reindex(price.index).ffill().bfill() if t in low_df.columns else price
            patterns, pat_bonus = detect_patterns(o_s, h_s, l_s, price)

            feat = pd.DataFrame(index=price.index)
            feat["ret_1d"] = price.pct_change(1)
            feat["ret_3d"] = price.pct_change(3)
            feat["ret_10d"] = price.pct_change(10)
            sma50 = price.rolling(50).mean().replace(0, np.nan)
            feat["ma_ratio"] = (price.rolling(10).mean() / sma50) - 1.0
            feat["vol_14"] = feat["ret_1d"].rolling(14).std()

            d = price.diff()
            gain = d.clip(lower=0).rolling(14).mean()
            loss = (-d.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
            feat["rsi_14"] = 100.0 - (100.0 / (1.0 + (gain / loss)))

            for m in ["^GSPC", "INR=X", "^INDIAVIX"]:
                if m in macro_df.columns:
                    al = macro_df[m].reindex(price.index).ffill()
                    feat[f"{m}_lag"] = al.shift(1) if m == "^INDIAVIX" else al.pct_change(5).shift(1)

            fcols = list(feat.columns)
            feat = feat.replace([np.inf, -np.inf], np.nan)
            fut = price.shift(-3)  # Shorter 3-day horizon aligned to micro-swing/intraday edge
            feat["target"] = pd.Series(np.where(fut.isna(), np.nan, (fut > price).astype(float)), index=price.index)

            valid_lat = feat.dropna(subset=fcols)
            train = feat.dropna(subset=fcols + ["target"])
            if valid_lat.empty or len(train) < 40:
                ens_p = 0.50
            else:
                X, y = train[fcols].astype(float), train["target"].astype(int)
                if y.nunique() < 2:
                    ens_p = 0.50
                else:
                    rf = RandomForestClassifier(n_estimators=90, max_depth=4, random_state=42).fit(X, y)
                    gb = make_boost().fit(X, y)
                    x_now = valid_lat.iloc[[-1]][fcols].astype(float)
                    ens_p = (prob_one(rf, x_now) + prob_one(gb, x_now)) / 2.0

            tr = pd.concat(
                [h_s - l_s, (h_s - price.shift(1)).abs(), (l_s - price.shift(1)).abs()],
                axis=1,
            ).max(axis=1)
            daily_atr = float(tr.rolling(14).mean().iloc[-1])
            if np.isnan(daily_atr) or daily_atr <= 0:
                daily_atr = float(price.iloc[-1] * 0.018)

            news_sc = get_news_sentiment(t)
            composite = float(np.clip(
                (0.55 * ens_p) + (0.20 * ((news_sc + 1.0) / 2.0)) + (0.25 * (0.5 + pat_bonus * 3.0)),
                0.0, 1.0,
            ))
            kelly_w = quarter_kelly_weight(composite, ATR_TARGET_MULT / ATR_STOP_MULT)
            bias = "BULLISH" if composite >= 0.52 else ("BEARISH" if composite <= 0.42 else "NEUTRAL")

            picks[t] = {
                "bias": bias,
                "ai_prob": round(ens_p * 100, 1),
                "news": round(news_sc, 2),
                "composite": round(composite * 100, 1),
                "kelly_weight": round(kelly_w * 100, 2),
                "daily_atr": round(daily_atr, 2),
                "last_close": round(float(price.iloc[-1]), 2),
                "patterns": patterns or ["Range Scalp"],
            }
            print(f"  [Pick] {t}: {bias} | Score {picks[t]['composite']} | {', '.join(picks[t]['patterns'])}")
        except Exception as e:
            print(f"  [Skip] {t}: {e}")

    plan = {"date": TODAY_STR, "created_at": NOW_IST, "picks": picks}
    with open(PLAN_FILE, "w", encoding="utf-8") as f:
        json.dump(plan, f, indent=2, default=str)

    top_lines = [
        f"- {t}: {p['bias']} {p['composite']}/100 | Kelly {p['kelly_weight']}% | {', '.join(p['patterns'])}"
        for t, p in sorted(picks.items(), key=lambda x: x[1]["composite"], reverse=True)[:6]
    ]
    alert_note = ""
    if top_lines:
        alert_note = send_notifications(f"INR 1Cr Dual-Engine Plan ({TODAY_STR})", "\n".join(top_lines))
    return plan, alert_note


# ==============================================================================
# 6. ENGINE A: 40% DEFENSIVE LONG-TERM CORE & TREASURY MANAGER
# ==============================================================================
def rebalance_engine_a_core(state, etf_prices, mf_prices, alerts):
    def calc_eq():
        val = float(state["cash"])
        for k, q in state["holdings"].items():
            if q <= 0:
                continue
            p = etf_prices.get(k) or mf_prices.get(k) or state["avg_buy"].get(k, 0.0)
            val += float(q) * float(p)
        return val

    total_eq = calc_eq()

    # 1. Mutual Funds (15% total: 3 x 5%)
    for mf_key, mf_query, target_w in MUTUAL_FUND_QUERIES:
        nav = mf_prices.get(mf_key)
        if not nav or nav <= 0:
            continue
        cur_units = float(state["holdings"].get(mf_key, 0.0))
        cur_w = (cur_units * nav) / total_eq if total_eq > 0 else 0.0
        if (target_w - cur_w) > 0.025:
            invest_amt = min((target_w - cur_w) * total_eq, max(0.0, state["cash"] - total_eq * INSTANT_CASH_BUFFER_W))
            if invest_amt >= 25000:
                units = round(invest_amt / nav, 3)
                prev_avg = float(state["avg_buy"].get(mf_key, 0.0))
                new_units = round(cur_units + units, 3)
                state["cash"] = float(state["cash"] - invest_amt)
                state["holdings"][mf_key] = new_units
                state["avg_buy"][mf_key] = float(((cur_units * prev_avg) + invest_amt) / new_units)
                state["asset_class"][mf_key] = "Mutual Fund"
                fname = state["mf_schemes"].get(mf_key, {}).get("name", mf_query)
                state["trades"].append({
                    "Time": NOW_IST, "Action": "MF BUY", "Asset": mf_key, "Qty": units,
                    "Price (₹)": round(nav, 2),
                    "Reason": f"Engine A Core (40% Anchor): {target_w*100:.0f}% MF Target @ AMFI NAV Rs {nav:.2f}",
                })
                alerts.append(f"[CORE] MF BUY {units}u {fname[:28]} @ Rs {nav:.2f}")

    # 2. Sovereign Bonds (10%) & Gold/Silver Hedges (10%)
    core_etfs = {BOND_TICKER: (TARGET_BOND_W, "Govt Bond")}
    for ht, hw in HEDGE_TICKERS.items():
        core_etfs[ht] = (hw, "Commodity Hedge")

    total_eq = calc_eq()
    for t, (target_w, cls_name) in core_etfs.items():
        p = etf_prices.get(t)
        if not p or p <= 0:
            continue
        cur_q = int(state["holdings"].get(t, 0))
        cur_w = (cur_q * p) / total_eq if total_eq > 0 else 0.0
        if (target_w - cur_w) > 0.02:
            spend = min((target_w - cur_w) * total_eq, max(0.0, state["cash"] - total_eq * INSTANT_CASH_BUFFER_W))
            qty = int(spend // (p * (1.0 + COST_RATE)))
            if qty > 0:
                cost = float(qty * p * (1.0 + COST_RATE))
                prev_a = float(state["avg_buy"].get(t, 0.0))
                state["cash"] = float(state["cash"] - cost)
                state["holdings"][t] = cur_q + qty
                state["avg_buy"][t] = float(((cur_q * prev_a) + cost) / (cur_q + qty))
                state["asset_class"][t] = cls_name
                state["trades"].append({
                    "Time": NOW_IST, "Action": "CORE BUY", "Asset": t, "Qty": qty,
                    "Price (₹)": round(p, 2),
                    "Reason": f"Engine A Core (40% Anchor): {cls_name} ({target_w*100:.0f}% target)",
                })
                alerts.append(f"[CORE] BUY {qty} {t} ({cls_name}) @ Rs {p:,.2f}")


def sweep_idle_cash_to_mm(state, mm_price, total_eq, alerts):
    if not mm_price or mm_price <= 0:
        return
    desired_cash = total_eq * INSTANT_CASH_BUFFER_W
    excess_cash = state["cash"] - desired_cash
    if excess_cash >= 75000:
        qty = int(excess_cash // (mm_price * 1.0005))
        if qty > 0:
            cost = float(qty * mm_price * 1.0005)
            prev_q = int(state["holdings"].get(MONEY_MARKET_TICKER, 0))
            prev_a = float(state["avg_buy"].get(MONEY_MARKET_TICKER, 0.0))
            state["cash"] = float(state["cash"] - cost)
            state["holdings"][MONEY_MARKET_TICKER] = prev_q + qty
            state["avg_buy"][MONEY_MARKET_TICKER] = float(((prev_q * prev_a) + cost) / (prev_q + qty))
            state["asset_class"][MONEY_MARKET_TICKER] = "Money Market"
            state["trades"].append({
                "Time": NOW_IST, "Action": "MM SWEEP", "Asset": MONEY_MARKET_TICKER, "Qty": qty,
                "Price (₹)": round(mm_price, 2),
                "Reason": "Treasury Sweep: Idle capital earning overnight TREPS yield",
            })
            alerts.append(f"[TREASURY] Parked Rs {cost:,.0f} into {qty} {MONEY_MARKET_TICKER}")


def redeem_mm_for_engine_b(state, needed_cash, mm_price, total_eq, alerts):
    """Redeems idle Money Market units for Engine B while NEVER touching Engine A's 5% core floor."""
    if state["cash"] >= needed_cash or not mm_price or mm_price <= 0:
        return
    mm_held = int(state["holdings"].get(MONEY_MARKET_TICKER, 0))
    core_floor_units = int((total_eq * CORE_LIQUID_FLOOR_W) // mm_price)
    redeemable_units = max(0, mm_held - core_floor_units)
    if redeemable_units <= 0:
        return
    shortfall = needed_cash - state["cash"]
    qty_sell = min(redeemable_units, int(np.ceil(shortfall / mm_price)))
    if qty_sell > 0:
        proceeds = float(qty_sell * mm_price * 0.9995)
        state["cash"] = float(state["cash"] + proceeds)
        state["holdings"][MONEY_MARKET_TICKER] = mm_held - qty_sell
        state["trades"].append({
            "Time": NOW_IST, "Action": "MM REDEEM", "Asset": MONEY_MARKET_TICKER, "Qty": qty_sell,
            "Price (₹)": round(mm_price, 2),
            "Reason": "Engine B Liquidity Release (5% Core MM Floor Preserved)",
        })
        alerts.append(f"[TREASURY] Released Rs {proceeds:,.0f} from {qty_sell} {MONEY_MARKET_TICKER}")


# ==============================================================================
# 7. ENGINE B: 5-MIN MICRO-TRADING SIGNAL ENGINE & CONCURRENT EXECUTOR
# ==============================================================================
def analyze_micro_intraday(ticker, fallback_price=None):
    """Fetches 5-minute intraday bars (fallback 15m -> daily close) for micro-profit triggers."""
    for interval, period in [("5m", "5d"), ("15m", "5d")]:
        try:
            df = yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False, threads=False)
            if df is not None and not df.empty:
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.loc[:, ~df.columns.duplicated()].dropna(subset=["Close"])
                if len(df) >= 22:
                    c = df["Close"].astype(float)
                    o = df["Open"].astype(float) if "Open" in df.columns else c
                    h = df["High"].astype(float) if "High" in df.columns else c
                    l = df["Low"].astype(float) if "Low" in df.columns else c
                    v = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(1.0, index=df.index)

                    typ = (h + l + c) / 3.0
                    today_mask = df.index.date == df.index[-1].date()
                    v_sum = float(v[today_mask].sum())
                    vwap = float((typ[today_mask] * v[today_mask]).sum() / v_sum) if v_sum > 0 else float(c.tail(20).mean())

                    ema5 = float(c.ewm(span=5).mean().iloc[-1])
                    ema13 = float(c.ewm(span=13).mean().iloc[-1])
                    ema21 = float(c.ewm(span=21).mean().iloc[-1])

                    d = c.diff()
                    gain = d.clip(lower=0).rolling(14).mean()
                    loss = (-d.clip(upper=0)).rolling(14).mean().replace(0, np.nan)
                    rsi = float((100.0 - (100.0 / (1.0 + (gain / loss)))).iloc[-1])
                    if np.isnan(rsi):
                        rsi = 50.0

                    ma20 = float(c.rolling(20).mean().iloc[-1])
                    sd20 = float(c.rolling(20).std().iloc[-1])
                    zscore = (float(c.iloc[-1]) - ma20) / sd20 if (not np.isnan(sd20) and sd20 > 0) else 0.0

                    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
                    intra_atr = float(tr.rolling(14).mean().iloc[-1])
                    if np.isnan(intra_atr) or intra_atr <= 0:
                        intra_atr = float(c.iloc[-1] * 0.005)

                    avg_v20 = float(v.tail(20).mean())
                    vol_ratio = float(v.iloc[-1] / avg_v20) if avg_v20 > 0 else 1.0
                    green_bar = float(c.iloc[-1]) >= float(o.iloc[-1])

                    return {
                        "price": float(c.iloc[-1]),
                        "vwap": vwap,
                        "ema5": ema5,
                        "ema13": ema13,
                        "ema21": ema21,
                        "rsi": rsi,
                        "zscore": zscore,
                        "intra_atr": intra_atr,
                        "vol_ratio": vol_ratio,
                        "green_bar": green_bar,
                        "interval": interval,
                    }
        except Exception:
            continue

    if fallback_price and fallback_price > 0:
        fp = float(fallback_price)
        return {
            "price": fp, "vwap": fp * 0.999, "ema5": fp, "ema13": fp * 0.9995, "ema21": fp * 0.999,
            "rsi": 52.0, "zscore": 0.1, "intra_atr": fp * 0.006, "vol_ratio": 1.1, "green_bar": True,
            "interval": "fallback",
        }
    return None


def classify_micro_entry(p_info, m, regime_name):
    """Multi-strategy signal classifier covering momentum, breakouts, pullbacks, and oversold bounces."""
    cur_p = m["price"]
    pats = p_info.get("patterns", [])
    comp = float(p_info.get("composite", 50.0))

    # Strategy 1: Oversold Mean-Reversion Snapback (Works even in High-VIX / Crash days)
    if (m["rsi"] <= 34.0 or m["zscore"] <= -1.7) and m["green_bar"] and comp >= 46.0:
        return "MEAN_REVERSION_SCALP", 1.05

    # In crash regime, restrict aggressive breakouts and only take snapbacks or top-tier momentum
    if regime_name == "HIGH_VOL_CRASH" and comp < 62.0:
        return None, 0.0

    # Strategy 2: Breakout + Volume Surge
    if any(p in pats for p in ("20D Donchian Breakout", "Bollinger Squeeze")) and cur_p >= m["vwap"] and m["rsi"] < 75.0:
        return "BREAKOUT_SURGE", 1.15

    # Strategy 3: Micro-Momentum Scalp (Fast EMA5 > EMA13 > VWAP)
    if cur_p > m["vwap"] and m["ema5"] > m["ema13"] and 45.0 <= m["rsi"] <= 73.0 and comp >= 52.0:
        return "MICRO_MOMENTUM_SCALP", 1.00

    # Strategy 4: VWAP Pullback Continuation on Bullish AI Picks
    if p_info.get("bias") == "BULLISH" and abs(cur_p - m["vwap"]) / max(m["vwap"], 1e-6) <= 0.005 and m["ema13"] >= m["ema21"] * 0.998:
        return "VWAP_PULLBACK", 0.95

    return None, 0.0


def compute_portfolio_risk_metrics(state, live_prices, total_eq):
    market_tickers = [t for t, q in state["holdings"].items() if q > 0 and not t.startswith("MF:")]
    if not market_tickers or total_eq <= 0:
        return {}
    try:
        raw = yf.download(market_tickers + ["^NSEI"], period="1y", auto_adjust=True, progress=False, threads=False)
        closes = extract_field(raw, "Close", market_tickers + ["^NSEI"]).dropna()
        rets = closes.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
        if len(rets) < 25:
            return {}

        weights = {
            t: (float(state["holdings"][t]) * float(live_prices.get(t, state["avg_buy"].get(t, 0.0)))) / total_eq
            for t in market_tickers if t in rets.columns
        }
        mf_weight = sum(
            (float(state["holdings"][k]) * float(live_prices.get(k, state["avg_buy"].get(k, 0.0)))) / total_eq
            for k in state["holdings"] if k.startswith("MF:") and state["holdings"][k] > 0
        )

        port_ret = pd.Series(0.0, index=rets.index)
        for t, w in weights.items():
            port_ret += rets[t] * w
        if "^NSEI" in rets.columns and mf_weight > 0:
            port_ret += rets["^NSEI"] * (mf_weight * 0.85)

        var_95_pct = float(np.percentile(port_ret, 5))
        tail = port_ret[port_ret <= var_95_pct]
        cvar_95_pct = float(tail.mean()) if len(tail) > 0 else var_95_pct
        ann_ret = float(port_ret.mean() * 252)
        ann_vol = float(port_ret.std() * np.sqrt(252))
        sharpe = (ann_ret - 0.065) / ann_vol if (not np.isnan(ann_vol) and ann_vol > 0) else 0.0
        down = port_ret[port_ret < 0]
        down_vol = float(down.std() * np.sqrt(252)) if len(down) >= 2 else 0.0
        sortino = (ann_ret - 0.065) / down_vol if (not np.isnan(down_vol) and down_vol > 0) else 0.0
        beta = float(port_ret.cov(rets["^NSEI"]) / rets["^NSEI"].var()) if ("^NSEI" in rets.columns and float(rets["^NSEI"].var()) > 0) else 0.0

        return {
            "var_95_pct": round(var_95_pct * 100, 2),
            "var_95_inr": round(abs(var_95_pct) * total_eq, 0),
            "cvar_95_pct": round(cvar_95_pct * 100, 2),
            "cvar_95_inr": round(abs(cvar_95_pct) * total_eq, 0),
            "ann_vol_pct": round(ann_vol * 100, 2) if not np.isnan(ann_vol) else 0.0,
            "sharpe": round(sharpe, 2),
            "sortino": round(sortino, 2),
            "beta_nifty": round(beta, 2),
        }
    except Exception as e:
        print(f"  [Risk Warning] {e}")
        return {}


# ==============================================================================
# 8. MAIN DUAL-ENGINE ORCHESTRATOR
# ==============================================================================
def main():
    try:
        print(f"=== Dual-Engine 40/60 Quant Desk ({NOW_IST}) ===")
        state = load_portfolio()
        regime = get_market_regime()
        print(f"  [Regime] {regime['regime']} | India VIX: {regime['vix']} | Nifty 1D: {regime['nifty_1d_pct']:+.2f}%")

        # Stage 1: Load or Generate Today's Multi-Strategy Plan
        plan = None
        plan_alert_status = "Reused today's plan"
        if os.path.exists(PLAN_FILE):
            try:
                with open(PLAN_FILE, "r", encoding="utf-8") as f:
                    cp = json.load(f)
                if cp.get("date") == TODAY_STR and cp.get("picks"):
                    plan = cp
            except Exception:
                pass
        if plan is None:
            plan, plan_alert_status = build_daily_strategy_plan()

        picks = plan.get("picks", {})

        # Fetch Core ETF & Mutual Fund Prices
        core_list = [MONEY_MARKET_TICKER, BOND_TICKER] + list(HEDGE_TICKERS.keys())
        etf_prices = {}
        try:
            core_raw = yf.download(core_list, period="5d", auto_adjust=True, progress=False, threads=False)
            core_closes = extract_field(core_raw, "Close", core_list)
            for t in core_list:
                if t in core_closes.columns and not core_closes[t].dropna().empty:
                    etf_prices[t] = float(core_closes[t].dropna().iloc[-1])
        except Exception as e:
            print(f"  [Core ETF Warning] {e}")

        mf_prices = {}
        for mf_key, mf_q, _ in MUTUAL_FUND_QUERIES:
            nav, _, _ = fetch_mf_nav(mf_key, mf_q, state["mf_schemes"])
            if nav:
                mf_prices[mf_key] = nav

        # Fetch 5m/15m Intraday Micro-Data for Held Equities + All Shortlisted Picks
        held_equities = [
            t for t, q in state["holdings"].items()
            if q > 0 and state["asset_class"].get(t, "Equity") == "Equity"
        ]
        intraday = {}
        for t in list(dict.fromkeys(held_equities + list(picks.keys()))):
            fb_p = picks.get(t, {}).get("last_close") or state["avg_buy"].get(t)
            m = analyze_micro_intraday(t, fallback_price=fb_p)
            if m:
                intraday[t] = m
                etf_prices[t] = m["price"]

        alerts = []

        # --- RUN ENGINE A: 40% LONG-TERM CORE REBALANCE ---
        rebalance_engine_a_core(state, etf_prices, mf_prices, alerts)

        def calc_total_eq():
            val = float(state["cash"])
            for k, q in state["holdings"].items():
                if q <= 0:
                    continue
                p = etf_prices.get(k) or mf_prices.get(k) or state["avg_buy"].get(k, 0.0)
                val += float(q) * float(p)
            return val

        cur_eq = calc_total_eq()
        state["peak_portfolio_value"] = max(float(state.get("peak_portfolio_value", STARTING_CASH)), cur_eq)
        port_dd = (cur_eq - state["peak_portfolio_value"]) / state["peak_portfolio_value"]

        # Track Engine B unrealized + realized PnL for independent -4% Engine B circuit breaker
        unrealized_b = sum(
            float(state["holdings"][t]) * (etf_prices.get(t, state["avg_buy"].get(t, 0.0)) - float(state["avg_buy"].get(t, 0.0)))
            for t in held_equities
        )
        engine_b_pnl = float(state.get("realized_micro_pnl", 0.0)) + unrealized_b
        state["engine_b_peak_pnl"] = max(float(state.get("engine_b_peak_pnl", 0.0)), engine_b_pnl)
        engine_b_dd = (engine_b_pnl - state["engine_b_peak_pnl"]) / (STARTING_CASH * ENGINE_B_BUDGET_W)
        state["circuit_breaker"] = bool(port_dd <= -PORTFOLIO_CIRCUIT_DD or engine_b_dd <= -ENGINE_B_CIRCUIT_DD)

        is_eod_window = (NOW_DT.hour, NOW_DT.minute) >= (15, 10)

        # --- RUN ENGINE B (PART 1): ACTIVE MICRO-PROFIT HARVESTING & TRAILING EXITS ---
        for t in list(held_equities):
            if t not in intraday:
                continue
            qty = int(state["holdings"][t])
            if qty <= 0:
                continue
            m = intraday[t]
            cur_p = m["price"]
            avg_p = float(state["avg_buy"].get(t, cur_p))
            ret_pct = (cur_p - avg_p) / avg_p if avg_p > 0 else 0.0
            atr_v = float(picks.get(t, {}).get("daily_atr", cur_p * 0.015))

            peak_p = max(float(state["peak_price"].get(t, cur_p)), cur_p)
            state["peak_price"][t] = peak_p
            already_scaled = bool(state["scaled_out"].get(t, False))

            # 1) Partial Micro-Profit Booking (50% Scale-Out at +0.75% -> Move Stop to Breakeven!)
            if (not state["circuit_breaker"]) and (not already_scaled) and ret_pct >= MICRO_PARTIAL_TARGET_PCT and qty >= 2:
                sell_half = qty // 2
                proceeds = float(sell_half * cur_p * (1.0 - COST_RATE))
                realized = proceeds - (sell_half * avg_p)
                state["cash"] = float(state["cash"] + proceeds)
                state["holdings"][t] = qty - sell_half
                state["realized_micro_pnl"] = float(state.get("realized_micro_pnl", 0.0) + realized)
                state["scaled_out"][t] = True
                # Lock runner at breakeven + brokerage so trade cannot turn red
                state["stop_price"][t] = round(avg_p * (1.0 + COST_RATE * 1.5), 2)
                state["trades"].append({
                    "Time": NOW_IST, "Action": "MICRO PROFIT", "Asset": t, "Qty": sell_half,
                    "Price (₹)": round(cur_p, 2),
                    "Reason": f"Booked 50% Micro-Profit (+{ret_pct*100:.2f}%) | Runner Stop Locked @ Breakeven Rs {state['stop_price'][t]}",
                })
                alerts.append(f"[MICRO PROFIT] Sold 50% ({sell_half}) {t} @ Rs {cur_p:,.2f} (+Rs {realized:,.0f}) | Stop -> Breakeven")
                qty = state["holdings"][t]

            # 2) Update Tight Dynamic Trailing Stop
            base_stop = max(avg_p * (1.0 - MICRO_HARD_STOP_PCT), peak_p - (ATR_STOP_MULT * m["intra_atr"] * 2.0))
            if ret_pct >= 0.010:
                base_stop = max(base_stop, peak_p * (1.0 - MICRO_TRAIL_PCT))
            dyn_stop = max(float(state["stop_price"].get(t, 0.0)), base_stop)
            state["stop_price"][t] = round(dyn_stop, 2)
            targ_p = float(state["target_price"].get(t, avg_p * (1.0 + MICRO_FULL_TARGET_PCT)))

            # 3) Full Exit Checks
            exit_reason = None
            if state["circuit_breaker"]:
                exit_reason = f"ENGINE B CIRCUIT BREAKER (Port DD {port_dd*100:.1f}% | EngB DD {engine_b_dd*100:.1f}%)"
            elif cur_p <= dyn_stop:
                exit_reason = f"TRAIL/HARD STOP HIT (Rs {dyn_stop:,.2f})"
            elif cur_p >= targ_p:
                exit_reason = f"MICRO TARGET HIT (+{ret_pct*100:.2f}% @ Rs {targ_p:,.2f})"
            elif is_eod_window and ret_pct >= 0.0035:
                exit_reason = f"EOD MICRO-PROFIT LOCK (+{ret_pct*100:.2f}%)"
            elif cur_p < m["vwap"] and m["ema5"] < m["ema13"] and ret_pct >= 0.004:
                exit_reason = f"VWAP/EMA5 REVERSAL PROFIT LOCK (+{ret_pct*100:.2f}%)"
            elif picks.get(t, {}).get("bias") == "BEARISH" and ret_pct < 0:
                exit_reason = "AI ENSEMBLE BEARISH CUT"

            if exit_reason and qty > 0:
                proceeds = float(qty * cur_p * (1.0 - COST_RATE))
                t_pnl = proceeds - (qty * avg_p)
                state["cash"] = float(state["cash"] + proceeds)
                state["holdings"][t] = 0
                state["avg_buy"][t] = 0.0
                state["realized_micro_pnl"] = float(state.get("realized_micro_pnl", 0.0) + t_pnl)
                for d_map in ("peak_price", "stop_price", "target_price", "scaled_out", "entry_strategy"):
                    state[d_map].pop(t, None)
                state["trades"].append({
                    "Time": NOW_IST, "Action": "AUTO SELL", "Asset": t, "Qty": qty,
                    "Price (₹)": round(cur_p, 2),
                    "Reason": f"{exit_reason} | P&L Rs {t_pnl:+,.0f}",
                })
                alerts.append(f"[EXIT] SOLD {qty} {t} @ Rs {cur_p:,.2f} | P&L Rs {t_pnl:+,.0f} | {exit_reason}")

        # --- RUN ENGINE B (PART 2): CONCURRENT MULTI-TRADE ENTRY SCANNER ---
        if (not state["circuit_breaker"]) and (not is_eod_window):
            eq_now = calc_total_eq()
            engine_b_cap = eq_now * ENGINE_B_BUDGET_W
            active_eq_val = sum(
                float(state["holdings"][t]) * float(etf_prices.get(t, state["avg_buy"].get(t, 0.0)))
                for t in state["holdings"]
                if state["holdings"][t] > 0 and state["asset_class"].get(t) == "Equity"
            )
            open_eq_count = sum(
                1 for t, q in state["holdings"].items() if q > 0 and state["asset_class"].get(t) == "Equity"
            )

            # Evaluate all shortlisted stocks simultaneously and open multiple concurrent positions
            for t, p_info in sorted(picks.items(), key=lambda x: x[1]["composite"], reverse=True):
                if open_eq_count >= MAX_OPEN_EQUITIES or active_eq_val >= (engine_b_cap * 0.98):
                    break
                if state["holdings"].get(t, 0) > 0 or t not in intraday:
                    continue

                m = intraday[t]
                strat_name, strat_mult = classify_micro_entry(p_info, m, regime["regime"])
                if not strat_name:
                    continue

                cur_p = m["price"]
                stop_dist = min(cur_p * MICRO_HARD_STOP_PCT, max(ATR_STOP_MULT * m["intra_atr"] * 2.0, cur_p * 0.008))
                eff_risk_inr = eq_now * RISK_PER_TRADE_PCT * regime["size_mult"] * strat_mult
                kelly_cap_inr = eq_now * min(
                    max(float(p_info.get("kelly_weight", 5.0)) / 100.0, 0.045) * regime["size_mult"],
                    MAX_SINGLE_STOCK_W,
                )

                atr_risk_qty = int(eff_risk_inr // max(stop_dist, 0.01))
                kelly_qty = int(kelly_cap_inr // cur_p)
                rem_budget_qty = int(max(0.0, engine_b_cap - active_eq_val) // cur_p)
                buy_qty = min(atr_risk_qty, kelly_qty, rem_budget_qty)
                if buy_qty <= 0:
                    continue

                needed = float(buy_qty * cur_p * (1.0 + COST_RATE))
                redeem_mm_for_engine_b(
                    state, needed + (eq_now * INSTANT_CASH_BUFFER_W),
                    etf_prices.get(MONEY_MARKET_TICKER), eq_now, alerts,
                )
                if state["cash"] < needed:
                    # Fit smaller concurrent lot if partial cash is available
                    buy_qty = int(max(0.0, state["cash"] - eq_now * 0.01) // (cur_p * (1.0 + COST_RATE)))
                    if buy_qty <= 0:
                        continue
                    needed = float(buy_qty * cur_p * (1.0 + COST_RATE))

                stop_lvl = round(cur_p - stop_dist, 2)
                targ_lvl = round(cur_p * (1.0 + MICRO_FULL_TARGET_PCT), 2)
                state["cash"] = float(state["cash"] - needed)
                state["holdings"][t] = buy_qty
                state["avg_buy"][t] = float(needed / buy_qty)
                state["asset_class"][t] = "Equity"
                state["peak_price"][t] = cur_p
                state["stop_price"][t] = stop_lvl
                state["target_price"][t] = targ_lvl
                state["scaled_out"][t] = False
                state["entry_strategy"][t] = strat_name
                active_eq_val += needed
                open_eq_count += 1

                reason = (
                    f"Engine B [{strat_name}] | AI {p_info['composite']}/100 | RSI {m['rsi']:.0f} | "
                    f"50% Book @ Rs {cur_p*(1+MICRO_PARTIAL_TARGET_PCT):.2f} | Stop Rs {stop_lvl} | Target Rs {targ_lvl}"
                )
                state["trades"].append({
                    "Time": NOW_IST, "Action": "MICRO BUY", "Asset": t, "Qty": buy_qty,
                    "Price (₹)": round(cur_p, 2), "Reason": reason,
                })
                alerts.append(f"[MICRO BUY] {buy_qty} {t} @ Rs {cur_p:,.2f} (Rs {needed:,.0f}) | {strat_name}")

        # Park any remaining idle Engine B cash in Overnight Money Market (LIQUIDCASE.NS)
        sweep_idle_cash_to_mm(state, etf_prices.get(MONEY_MARKET_TICKER), calc_total_eq(), alerts)

        # Final Accounting & Risk Metrics
        final_val = calc_total_eq()
        pnl = final_val - STARTING_CASH
        all_prices = {**etf_prices, **mf_prices}
        state["risk_metrics"] = compute_portfolio_risk_metrics(state, all_prices, final_val)
        state["last_run"] = NOW_IST
        state["latest_signals"] = picks
        state["equity_history"] = [e for e in state["equity_history"] if e.get("date") != TODAY_STR]
        state["equity_history"].append({
            "date": TODAY_STR, "total_value": round(final_val, 2),
            "cash": round(state["cash"], 2), "pnl": round(pnl, 2),
        })

        # Compute Sleeve Breakdown for Reporting
        engine_a_val = sum(
            float(state["holdings"][k]) * float(all_prices.get(k, state["avg_buy"].get(k, 0.0)))
            for k in state["holdings"]
            if state["holdings"][k] > 0 and state["asset_class"].get(k) in ("Mutual Fund", "Govt Bond", "Commodity Hedge")
        ) + min(
            float(state["holdings"].get(MONEY_MARKET_TICKER, 0)) * float(etf_prices.get(MONEY_MARKET_TICKER, 0.0)),
            final_val * CORE_LIQUID_FLOOR_W,
        )
        engine_b_eq_val = sum(
            float(state["holdings"][k]) * float(all_prices.get(k, state["avg_buy"].get(k, 0.0)))
            for k in state["holdings"]
            if state["holdings"][k] > 0 and state["asset_class"].get(k) == "Equity"
        )
        active_positions = sum(
            1 for k, q in state["holdings"].items() if q > 0 and state["asset_class"].get(k) == "Equity"
        )

        # Instant Execution Notification
        exec_alert_status = "No new executions this cycle"
        if alerts:
            body = (
                f"Time: {NOW_IST} | Regime: {regime['regime']} (VIX {regime['vix']})\n"
                f"Total Equity: Rs {final_val:,.2f} (P&L: Rs {pnl:+,.2f})\n"
                f"Engine A Core: Rs {engine_a_val:,.0f} | Engine B Active ({active_positions} trades): Rs {engine_b_eq_val:,.0f}\n\n"
                "Executions:\n" + "\n".join(f"- {a}" for a in alerts[:15])
            )
            exec_alert_status = send_notifications(f"INR 1Cr Dual-Engine: {len(alerts)} Trade(s)", body)

        # Consolidated End-of-Day Total Trades Summary (once per day at/after 3:15 PM IST)
        if (NOW_DT.hour, NOW_DT.minute) >= (15, 15) and state.get("last_daily_summary_date") != TODAY_STR:
            today_trades = [tr for tr in state["trades"] if str(tr.get("Time", "")).startswith(TODAY_STR)]
            summary_lines = [
                f"- {str(tr.get('Time', '')).split(' ', 1)[-1]} | {tr.get('Action')} {tr.get('Qty')} {tr.get('Asset')} @ Rs {float(tr.get('Price (₹)', 0)):,.2f}"
                for tr in today_trades
            ]
            trades_block = "\n".join(summary_lines) if summary_lines else "- No trades executed today."
            eod_body = (
                f"Date: {TODAY_STR} (Sent {NOW_IST})\n"
                f"Total Trades Today: {len(today_trades)} | Active Micro Positions: {active_positions}\n"
                f"Closing Virtual Equity: Rs {final_val:,.2f} (Total P&L: Rs {pnl:+,.2f})\n"
                f"Realized Micro-Trading P&L: Rs {state.get('realized_micro_pnl', 0.0):+,.2f}\n\n"
                f"Full Trade Log:\n{trades_block}"
            )
            send_notifications(f"INR 1Cr Dual-Engine EOD ({TODAY_STR}): {len(today_trades)} Trade(s)", eod_body)
            state["last_daily_summary_date"] = TODAY_STR

        with open(PORTFOLIO_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, default=str)

        # GitHub Actions Summary Table (Readable directly on iPad)
        top_rows = "\n".join(
            f"| {t} | {p['bias']} | {p['composite']}/100 | {p['kelly_weight']}% | {', '.join(p['patterns'])} |"
            for t, p in sorted(picks.items(), key=lambda x: x[1]["composite"], reverse=True)[:10]
        )
        exec_md = "\n".join(f"- {a}" for a in alerts) if alerts else "- No new trades fired on this cycle."
        write_step_summary(
            f"## 40/60 Dual-Engine Run Summary ({NOW_IST})\n\n"
            f"- **Market Regime:** `{regime['regime']}` (India VIX: `{regime['vix']}`, Nifty 1D: `{regime['nifty_1d_pct']:+.2f}%`)\n"
            f"- **Total Virtual Equity:** Rs {final_val:,.2f} (P&L: Rs {pnl:+,.2f})\n"
            f"- **Engine A (40% Defensive Core):** Rs {engine_a_val:,.0f} ({engine_a_val/final_val*100:.1f}%)\n"
            f"- **Engine B (60% Active Micro Sleeve):** Rs {engine_b_eq_val:,.0f} across **{active_positions}/{MAX_OPEN_EQUITIES}** concurrent positions\n"
            f"- **Alerts:** Plan ({plan_alert_status}) | Executions ({exec_alert_status})\n\n"
            f"### Top Strategy & Pattern Picks\n\n"
            f"| Stock | Bias | Score | Kelly | Patterns |\n"
            f"|---|---|---:|---:|---|\n"
            f"{top_rows}\n\n"
            f"### Executions This Cycle\n\n{exec_md}\n"
        )
        print(f"Done | Equity: Rs {final_val:,.2f} | Core: Rs {engine_a_val:,.0f} | Micro ({active_positions}): Rs {engine_b_eq_val:,.0f}")

    except Exception as exc:
        tb = traceback.format_exc()
        write_step_summary(f"## Dual-Engine Bot Error ({NOW_IST})\n\n```text\n{tb[-2500:]}\n```\n")
        print(tb)
        raise exc


if __name__ == "__main__":
    main()
