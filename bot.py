import io
import json
import os
import smtplib
import time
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
# 1. CONFIGURATION (100% Virtual Paper-Trading Sandbox)
# ==============================================================================
PORTFOLIO_FILE = "portfolio.json"
PLAN_FILE = "daily_plan.json"
STARTING_CASH = 100000.0        # Virtual ₹1,00,000

TOP_DAILY_PICKS = 10            # How many top stocks Stage 1 selects each morning
MAX_OPEN_POSITIONS = 5          # Diversify across at most 5 simultaneous stocks
MAX_WEIGHT_PER_STOCK = 0.22     # Never put >22% of portfolio into one stock
MIN_CASH_BUFFER = 0.10          # Always protect at least 10% cash
RISK_PER_TRADE_PCT = 0.015      # Risk 1.5% of portfolio equity per trade (ATR sizing)
ATR_STOP_MULT = 2.0             # Stop-loss distance = 2.0 x ATR
ATR_TARGET_MULT = 3.5           # Take-profit distance = 3.5 x ATR (1.75:1 reward/risk)
COST_RATE = 0.0015              # Simulated 0.15% Indian brokerage + STT + slippage

MACRO_TICKERS = ["^GSPC", "INR=X", "^INDIAVIX"]
FALLBACK_UNIVERSE = [
    "NIFTYBEES.NS", "GOLDBEES.NS", "BANKBEES.NS", "RELIANCE.NS", "TCS.NS",
    "HDFCBANK.NS", "ICICIBANK.NS", "BHARTIARTL.NS", "SBIN.NS", "INFY.NS",
    "ITC.NS", "HINDUNILVR.NS", "LT.NS", "BAJFINANCE.NS", "HCLTECH.NS",
    "MARUTI.NS", "SUNPHARMA.NS", "M&M.NS", "KOTAKBANK.NS", "TITAN.NS",
    "AXISBANK.NS", "NTPC.NS", "TATAMOTORS.NS", "ADANIENT.NS", "WIPRO.NS",
    "TATASTEEL.NS", "TRENT.NS", "HAL.NS", "BEL.NS", "DRREDDY.NS",
    "CIPLA.NS", "ASIANPAINT.NS", "ONGC.NS", "POWERGRID.NS", "JSWSTEEL.NS",
]

IST = timezone(timedelta(hours=5, minutes=30))
NOW_DT = datetime.now(IST)
NOW_IST = NOW_DT.strftime("%Y-%m-%d %H:%M IST")
TODAY_STR = NOW_DT.strftime("%Y-%m-%d")


# ==============================================================================
# 2. INSTANT NOTIFICATION ENGINE (GMAIL + NTFY IPAD PUSH)
# ==============================================================================
def send_notifications(subject, body):
    """Sends both Email (Gmail SMTP) and iPad Push (ntfy.sh) if configured in GitHub Secrets."""
    # A) Instant iPad/Phone Push via ntfy.sh (free, zero signup)
    ntfy_topic = os.getenv("NTFY_TOPIC", "").strip()
    if ntfy_topic:
        try:
            requests.post(
                f"https://ntfy.sh/{ntfy_topic}",
                data=body.encode("utf-8"),
                headers={"Title": subject, "Priority": "4"},
                timeout=8,
            )
            print("  [Alert] ntfy push notification sent.")
        except Exception as e:
            print(f"  [Alert Warning] ntfy failed: {e}")

    # B) Gmail SMTP Email Alert
    sender = os.getenv("EMAIL_SENDER", "").strip()
    app_password = os.getenv("EMAIL_PASSWORD", "").strip()
    receiver = os.getenv("EMAIL_RECEIVER", "").strip() or sender
    if sender and app_password and receiver:
        try:
            msg = EmailMessage()
            msg["Subject"] = subject
            msg["From"] = sender
            msg["To"] = receiver
            msg.set_content(body)
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=10) as smtp:
                smtp.login(sender, app_password)
                smtp.send_message(msg)
            print("  [Alert] Email notification sent.")
        except Exception as e:
            print(f"  [Alert Warning] Email failed: {e}")


# ==============================================================================
# 3. PORTFOLIO & UNIVERSE LOADERS
# ==============================================================================
def load_portfolio():
    if os.path.exists(PORTFOLIO_FILE):
        with open(PORTFOLIO_FILE, "r") as f:
            data = json.load(f)
        for k, v in [("peak_price", {}), ("stop_price", {}), ("target_price", {}),
                     ("equity_history", []), ("latest_signals", {})]:
            data.setdefault(k, v)
        return data
    return {
        "starting_cash": STARTING_CASH,
        "cash": STARTING_CASH,
        "holdings": {},
        "avg_buy": {},
        "peak_price": {},
        "stop_price": {},
        "target_price": {},
        "trades": [],
        "equity_history": [],
        "latest_signals": {},
        "last_run": None,
    }


def fetch_nse_universe():
    """Fetches NSE Nifty 200 liquid universe (all top listed companies) safely."""
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
    urls = [
        "https://nsearchives.nseindia.com/content/indices/ind_nifty200list.csv",
        "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
    ]
    for url in urls:
        try:
            r = requests.get(url, headers=headers, timeout=8)
            r.raise_for_status()
            df = pd.read_csv(io.BytesIO(r.content))
            df.columns = [c.strip().upper() for c in df.columns]
            if "SYMBOL" in df.columns:
                syms = [f"{s.strip()}.NS" for s in df["SYMBOL"].dropna().astype(str) if s.strip()]
                if len(syms) > 200:
                    # Sample liquid core + rotating daily slice from full NSE list to stay safe on rate limits
                    day_seed = int(NOW_DT.strftime("%Y%m%d"))
                    rng = np.random.default_rng(day_seed)
                    extra = list(rng.choice(syms, size=140, replace=False))
                    return list(dict.fromkeys(FALLBACK_UNIVERSE + extra))
                return list(dict.fromkeys(["NIFTYBEES.NS", "GOLDBEES.NS"] + syms))
        except Exception:
            continue
    return FALLBACK_UNIVERSE


def extract_field(raw, field, tickers):
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if field in raw.columns.get_level_values(0):
            out = raw[field]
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
    return out.dropna(axis=1, how="all").ffill()


def get_news_sentiment(ticker):
    analyzer = SentimentIntensityAnalyzer()
    clean_name = ticker.replace(".NS", "").replace(".BO", "")
    query = f"{clean_name} NSE stock India"
    scores = []
    rss_url = f"https://news.google.com/rss/search?q={urllib.parse.quote_plus(query)}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = requests.get(rss_url, headers={"User-Agent": "Mozilla/5.0"}, timeout=6)
        if r.status_code == 200:
            root = ET.fromstring(r.content)
            for item in root.findall(".//item")[:6]:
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


# ==============================================================================
# 4. STAGE 1: MORNING QUANT SCREENER & AI STRATEGY PLANNER
# ==============================================================================
def build_daily_strategy_plan():
    print(f"=== STAGE 1: Scanning NSE Universe for Today's Plan ({NOW_IST}) ===")
    universe = fetch_nse_universe()
    print(f"Scanning {len(universe)} NSE stocks in safe chunks...")

    candidates = []
    chunk_size = 45
    for i in range(0, len(universe), chunk_size):
        batch = universe[i : i + chunk_size]
        try:
            raw = yf.download(batch, period="3mo", auto_adjust=True, progress=False, threads=False)
            closes = extract_field(raw, "Close", batch)
            vols = extract_field(raw, "Volume", batch)
            for t in closes.columns:
                s = closes[t].dropna()
                if len(s) < 40:
                    continue
                last_p = float(s.iloc[-1])
                if last_p < 50:  # Skip illiquid micro-price stocks
                    continue
                v = vols[t].dropna() if t in vols.columns else pd.Series([0])
                avg_vol = float(v.tail(20).mean()) if len(v) >= 5 else 0.0
                if (last_p * avg_vol) < 2e7:  # Require >= ₹2 Cr daily turnover liquidity
                    continue

                ret_5d = float(s.iloc[-1] / s.iloc[-6] - 1.0)
                ret_20d = float(s.iloc[-1] / s.iloc[-21] - 1.0)
                ma_trend = float(s.tail(10).mean() / s.tail(30).mean() - 1.0)
                vol_surge = float(v.iloc[-1] / avg_vol) if avg_vol > 0 else 1.0

                # Fast math factor score (Momentum + Trend + Volume Surge)
                math_score = (ret_5d * 100 * 0.4) + (ret_20d * 100 * 0.3) + (ma_trend * 100 * 0.2) + (min(vol_surge, 3.0) * 1.5)
                candidates.append({"ticker": t, "math_score": math_score, "last_price": last_p})
        except Exception as e:
            print(f"  Chunk {i} warning: {e}")
        time.sleep(0.8)  # Gentle pause to respect Yahoo Finance rate limits

    if not candidates:
        shortlist = FALLBACK_UNIVERSE[:TOP_DAILY_PICKS]
    else:
        cand_df = pd.DataFrame(candidates).sort_values("math_score", ascending=False)
        # Keep top momentum stocks + top oversold mean-reversion candidates
        top_mom = cand_df.head(TOP_DAILY_PICKS)["ticker"].tolist()
        shortlist = list(dict.fromkeys(top_mom))

    print(f"Top {len(shortlist)} shortlisted by Math Screener: {shortlist}")

    # Deep Ensemble AI + Macro + News scoring on the Top Shortlist
    raw_2y = yf.download(shortlist + MACRO_TICKERS, period="2y", auto_adjust=True, progress=False, threads=False)
    close_2y = extract_field(raw_2y, "Close", shortlist + MACRO_TICKERS)
    high_2y = extract_field(raw_2y, "High", shortlist + MACRO_TICKERS)
    low_2y = extract_field(raw_2y, "Low", shortlist + MACRO_TICKERS)
    macro_df = close_2y[[m for m in MACRO_TICKERS if m in close_2y.columns]]

    picks = {}
    for t in shortlist:
        if t not in close_2y.columns:
            continue
        price = close_2y[t].dropna()
        if len(price) < 90:
            continue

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

        fcols = list(feat.columns)
        future_p = price.shift(-5)
        feat["target"] = pd.Series(np.where(future_p.isna(), np.nan, (future_p > price).astype(float)), index=price.index)

        valid_latest = feat.dropna(subset=fcols)
        train = feat.dropna(subset=fcols + ["target"])
        if valid_latest.empty or len(train) < 50:
            continue

        X, y = train[fcols], train["target"].astype(int)
        if y.nunique() < 2:
            ens_prob = 0.50
        else:
            rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42).fit(X, y)
            gb = make_boost_model().fit(X, y)
            latest_X = valid_latest.iloc[[-1]][fcols]
            ens_prob = (prob_of_one(rf, latest_X) + prob_of_one(gb, latest_X)) / 2.0

        # Daily 14-day ATR for position sizing & stop/target math
        if t in high_2y.columns and t in low_2y.columns:
            h, l = high_2y[t].reindex(price.index), low_2y[t].reindex(price.index)
            tr = pd.concat([h - l, (h - price.shift(1)).abs(), (l - price.shift(1)).abs()], axis=1).max(axis=1)
            daily_atr = float(tr.rolling(14).mean().iloc[-1])
        else:
            daily_atr = float(price.iloc[-1] * 0.02)

        news_score = get_news_sentiment(t)
        composite = (0.72 * ens_prob) + (0.28 * ((news_score + 1.0) / 2.0))
        bias = "BULLISH" if composite >= 0.54 else ("BEARISH" if composite <= 0.44 else "NEUTRAL")

        picks[t] = {
            "bias": bias,
            "ai_prob": round(ens_prob * 100, 1),
            "news": round(news_score, 2),
            "composite": round(composite * 100, 1),
            "daily_atr": round(daily_atr, 2),
        }

    plan = {"date": TODAY_STR, "created_at": NOW_IST, "picks": picks}
    with open(PLAN_FILE, "w") as f:
        json.dump(plan, f, indent=2)

    # Send Morning Briefing Alert
    bull_lines = [f"• {t}: Score {p['composite']}/100 (AI {p['ai_prob']}%, News {p['news']:+.2f})"
                  for t, p in sorted(picks.items(), key=lambda x: x[1]["composite"], reverse=True)[:5]]
    send_notifications(
        f"Quant Morning Plan ({TODAY_STR})",
        f"Scanned {len(universe)} NSE stocks -> Selected Top {len(picks)} for intraday trading:\n" + "\n".join(bull_lines),
    )
    return plan


# ==============================================================================
# 5. STAGE 2: INTRADAY TIMING (VWAP + EMA) & AUTONOMOUS PAPER EXECUTION
# ==============================================================================
def analyze_intraday_15m(ticker):
    """Fetches 15-min intraday candles to compute VWAP, EMA 9/21, and RSI for entry/exit timing."""
    try:
        df = yf.download(ticker, period="5d", interval="15m", auto_adjust=True, progress=False, threads=False)
        if df is None or df.empty:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna(subset=["Close"])
        if len(df) < 25:
            return None

        close = df["Close"].astype(float)
        vol = df["Volume"].astype(float) if "Volume" in df.columns else pd.Series(1.0, index=df.index)
        typical = (df["High"] + df["Low"] + close) / 3.0

        # Intraday VWAP over most recent trading session
        last_day = df.index[-1].date()
        today_mask = df.index.date == last_day
        t_vol = vol[today_mask]
        if t_vol.sum() > 0:
            vwap = float((typical[today_mask] * t_vol).sum() / t_vol.sum())
        else:
            vwap = float(close.tail(20).mean())

        ema9 = float(close.ewm(span=9).mean().iloc[-1])
        ema21 = float(close.ewm(span=21).mean().iloc[-1])

        delta = close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rsi = float((100 - (100 / (1 + (gain / loss.replace(0, np.nan))))).iloc[-1])

        return {
            "price": float(close.iloc[-1]),
            "vwap": vwap,
            "ema9": ema9,
            "ema21": ema21,
            "rsi": rsi if not np.isnan(rsi) else 50.0,
        }
    except Exception:
        return None


def main():
    print(f"=== Autonomous Quant Intraday Bot ({NOW_IST}) ===")
    state = load_portfolio()

    # Load today's morning plan (or build it on the first run of the day)
    plan = None
    if os.path.exists(PLAN_FILE):
        with open(PLAN_FILE, "r") as f:
            candidate_plan = json.load(f)
        if candidate_plan.get("date") == TODAY_STR and candidate_plan.get("picks"):
            plan = candidate_plan

    if plan is None:
        plan = build_daily_strategy_plan()

    picks = plan["picks"]
    held_tickers = [t for t, q in state["holdings"].items() if q > 0]
    active_universe = list(dict.fromkeys(held_tickers + list(picks.keys())))

    # Fetch live 15-minute intraday metrics for open positions + today's picks
    intraday = {}
    for t in active_universe:
        metrics = analyze_intraday_15m(t)
        if metrics:
            intraday[t] = metrics

    if not intraday:
        print("No intraday quotes available right now. Exiting cleanly.")
        return

    executed_alerts = []

    def total_equity():
        h_val = sum(
            state["holdings"].get(t, 0) * intraday.get(t, {}).get("price", state["avg_buy"].get(t, 0.0))
            for t in state["holdings"] if state["holdings"].get(t, 0) > 0
        )
        return state["cash"] + h_val

    # --- A) EXIT ENGINE: Check Open Positions First (Stop-Loss, Take-Profit, Breakdown) ---
    for t in list(held_tickers):
        if t not in intraday:
            continue
        qty = state["holdings"][t]
        m = intraday[t]
        cur_p = m["price"]
        avg_p = state["avg_buy"].get(t, cur_p)
        daily_atr = picks.get(t, {}).get("daily_atr", cur_p * 0.02)

        # Trail the stop upward as price makes new highs
        peak_p = max(state["peak_price"].get(t, cur_p), cur_p)
        state["peak_price"][t] = peak_p
        dynamic_stop = max(state["stop_price"].get(t, 0.0), peak_p - (ATR_STOP_MULT * daily_atr))
        state["stop_price"][t] = round(dynamic_stop, 2)
        target_p = state["target_price"].get(t, avg_p + (ATR_TARGET_MULT * daily_atr))

        exit_reason = None
        if cur_p <= dynamic_stop:
            exit_reason = f"ATR TRAILING STOP HIT (Stop ₹{dynamic_stop:.2f})"
        elif cur_p >= target_p:
            exit_reason = f"TAKE-PROFIT TARGET HIT (Target ₹{target_p:.2f})"
        elif cur_p < m["vwap"] and m["ema9"] < m["ema21"] and cur_p > avg_p * 1.005:
            exit_reason = "INTRADAY VWAP/EMA BREAKDOWN (Locking Profit)"
        elif picks.get(t, {}).get("bias") == "BEARISH":
            exit_reason = "DAILY AI FLIPPED BEARISH"

        if exit_reason:
            proceeds = qty * cur_p * (1.0 - COST_RATE)
            trade_pnl = proceeds - (qty * avg_p)
            state["cash"] += proceeds
            state["holdings"][t] = 0
            state["avg_buy"][t] = 0.0
            state["peak_price"].pop(t, None)
            state["stop_price"].pop(t, None)
            state["target_price"].pop(t, None)

            trade_rec = {
                "Time": NOW_IST, "Action": "AUTO SELL", "Asset": t,
                "Qty": qty, "Price (₹)": round(cur_p, 2), "Reason": exit_reason,
            }
            state["trades"].append(trade_rec)
            msg = f"SOLD {qty} {t} @ ₹{cur_p:,.2f} | Trade P&L: ₹{trade_pnl:+,.2f} | Reason: {exit_reason}"
            executed_alerts.append(msg)
            print("  ->", msg)

    # --- B) ENTRY ENGINE: Select Best Intraday Entries & Calculate Math Position Size ---
    open_count = sum(1 for q in state["holdings"].values() if q > 0)
    ranked_picks = sorted(picks.items(), key=lambda x: x[1]["composite"], reverse=True)

    for t, p_info in ranked_picks:
        if open_count >= MAX_OPEN_POSITIONS:
            break
        if state["holdings"].get(t, 0) > 0 or t not in intraday:
            continue
        if p_info["bias"] != "BULLISH":
            continue

        m = intraday[t]
        cur_p = m["price"]
        # Intraday timing filter: Above VWAP + EMA9 > EMA21 + Not overbought
        if not (cur_p > m["vwap"] and m["ema9"] > m["ema21"] and m["rsi"] < 72):
            continue

        eq = total_equity()
        daily_atr = max(p_info["daily_atr"], cur_p * 0.01)
        stop_dist = ATR_STOP_MULT * daily_atr

        # Math Position Sizing: min(ATR Risk Budget Size, Max Weight Cap, Cash Above Floor)
        risk_rupees = eq * RISK_PER_TRADE_PCT
        qty_by_risk = int(risk_rupees // stop_dist)
        qty_by_cap = int((eq * MAX_WEIGHT_PER_STOCK) // cur_p)
        spendable_cash = max(0.0, state["cash"] - (eq * MIN_CASH_BUFFER))
        qty_by_cash = int(spendable_cash // (cur_p * (1.0 + COST_RATE)))
        buy_qty = min(qty_by_risk, qty_by_cap, qty_by_cash)

        if buy_qty <= 0:
            continue

        cost = buy_qty * cur_p * (1.0 + COST_RATE)
        stop_lvl = round(cur_p - stop_dist, 2)
        target_lvl = round(cur_p + (ATR_TARGET_MULT * daily_atr), 2)

        state["cash"] -= cost
        state["holdings"][t] = buy_qty
        state["avg_buy"][t] = cost / buy_qty
        state["peak_price"][t] = cur_p
        state["stop_price"][t] = stop_lvl
        state["target_price"][t] = target_lvl
        open_count += 1

        reason = f"AI {p_info['composite']}/100 + Intraday >VWAP & EMA9>21 | Stop ₹{stop_lvl} | Target ₹{target_lvl}"
        state["trades"].append({
            "Time": NOW_IST, "Action": "AUTO BUY", "Asset": t,
            "Qty": buy_qty, "Price (₹)": round(cur_p, 2), "Reason": reason,
        })
        msg = f"BOUGHT {buy_qty} {t} @ ₹{cur_p:,.2f} (₹{cost:,.0f}) | {reason}"
        executed_alerts.append(msg)
        print("  ->", msg)

    # --- C) SAVE STATE & SEND INSTANT TRADE ALERTS ---
    final_val = total_equity()
    pnl = final_val - state["starting_cash"]
    state["last_run"] = NOW_IST
    state["latest_signals"] = picks
    state["equity_history"] = [e for e in state["equity_history"] if e.get("date") != TODAY_STR]
    state["equity_history"].append({
        "date": TODAY_STR,
        "total_value": round(final_val, 2),
        "cash": round(state["cash"], 2),
        "pnl": round(pnl, 2),
    })

    with open(PORTFOLIO_FILE, "w") as f:
        json.dump(state, f, indent=2)

    if executed_alerts:
        alert_body = (
            f"Run Time: {NOW_IST}\n"
            f"Virtual Portfolio: ₹{final_val:,.2f} (Total P&L: ₹{pnl:+,.2f})\n"
            f"Cash Left: ₹{state['cash']:,.2f}\n\n"
            "Trades Executed:\n" + "\n".join(f"• {a}" for a in executed_alerts)
        )
        send_notifications(f"Quant Bot Executed {len(executed_alerts)} Paper Trade(s)", alert_body)
    else:
        print(f"No entry/exit triggers fired this cycle. Portfolio: ₹{final_val:,.2f} (P&L: ₹{pnl:+,.2f})")


if __name__ == "__main__":
    main()
