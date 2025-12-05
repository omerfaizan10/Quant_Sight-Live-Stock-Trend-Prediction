# app.py — Live Quant Scanner with LLM narrative, Event Study, RF+LR ensemble ML,
# Peer Comparison, and polished PDF export (no DB). Robust to short/messy histories.

import io, os, math, re, textwrap
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import streamlit as st
import yfinance as yf
import feedparser

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

# ----- PDF (ReportLab)
from reportlab.lib.pagesizes import letter
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, HRFlowable

# ==============================
# Config / constants
# ==============================
st.set_page_config(page_title="QuantSight Trend Prediction (Live)", layout="wide")

TICKER_MENU = [
    "AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA","AMD","NFLX","AVGO",
    "JPM","BAC","V","MA","INTC","ADBE","CRM","ORCL","CSCO","DIS",
    "PYPL","SHOP","SQ","UBER","LYFT","TSM","IBM","NKE","KO"
]

LOOKBACK_DAYS_DEFAULT = 300
SPIKE_Z_DEFAULT = 3.0

# ==============================
# Utilities
# ==============================
def normalize_text(s: str) -> str:
    """Clean up weird whitespace/dashes so PDF renders nicely."""
    repl = {
        "\u2010":"-","\u2011":"-","\u2012":"-","\u2013":"-","\u2014":"-","\u2212":"-",
        "\u00A0":" ","\u2009":" ","\u202F":" "
    }
    for k, v in repl.items():
        s = s.replace(k, v)
    s = re.sub(r"\s{2,}", " ", s)
    return s.strip()

def safe_float(x, nd=None):
    try:
        v = float(x)
        return v if nd is None else float(f"{v:.{nd}f}")
    except Exception:
        return np.nan

# ==============================
# Data & Indicators (LIVE)
# ==============================
def _lower_cols(cols):
    """Lowercase even if columns are MultiIndex/tuples."""
    out = []
    for c in cols:
        if isinstance(c, tuple) or isinstance(c, list):
            out.append(str(c[0]).lower())
        else:
            out.append(str(c).lower())
    return out

def fetch_live_daily(ticker, lookback_days=365) -> pd.DataFrame:
    df = yf.download(
        tickers=ticker,
        period=f"{lookback_days}d",
        interval="1d",
        auto_adjust=False,
        progress=False,
    )
    if df is None or df.empty:
        return pd.DataFrame()

    df = df.reset_index()
    df = df.rename(columns={"Date": "date", "Datetime": "date"})
    df.columns = _lower_cols(df.columns)

    # Normalize names
    df = df.rename(columns={
        "adj close":"adj_close",
        "close":"close","open":"open","high":"high","low":"low","volume":"volume"
    })
    if "date" not in df.columns:
        # some old yfinance builds return index as DatetimeIndex
        df.insert(0, "date", df.index)

    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    # --- Indicators (robust) ---
    df["ret"] = df["close"].pct_change() * 100.0

    df["ma20"] = df["close"].rolling(20, min_periods=20).mean()
    df["ma50"] = df["close"].rolling(50, min_periods=50).mean()

    vma = df["volume"].rolling(20, min_periods=20).mean()
    vstd = df["volume"].rolling(20, min_periods=20).std()
    df["vol_z"] = (df["volume"] - vma) / vstd

    # RSI 14
    delta = df["close"].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    avg_gain = up.rolling(14, min_periods=14).mean()
    avg_loss = down.rolling(14, min_periods=14).mean().replace(0, np.nan)
    rs = avg_gain / avg_loss
    df["rsi14"] = 100 - (100 / (1 + rs))

    # Keep rows once indicators are ready
    df = df.dropna().reset_index(drop=True)
    return df

def plot_price(df: pd.DataFrame, ticker: str, thresh: float):
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(df["date"], df["close"], label="Close", linewidth=1.1)
    ax.plot(df["date"], df["ma20"], label="MA20", linewidth=1.0)
    ax.plot(df["date"], df["ma50"], label="MA50", linewidth=1.0)
    spikes = (df["vol_z"] >= float(thresh)) & df["vol_z"].notna()
    if spikes.any():
        ax.scatter(df.loc[spikes, "date"], df.loc[spikes, "close"],
                   s=36, marker="^", label=f"Vol spike ≥ {thresh}")
    ax.set_title(f"{ticker} — Price / MA20 / MA50 / Volume Spikes")
    ax.grid(True, alpha=0.25); ax.legend()
    st.pyplot(fig, clear_figure=True)

# ==============================
# Event study helpers
# ==============================
def compute_event_stats(df: pd.DataFrame, spike_mask: pd.Series):
    """Means at t+1/5/10 and CAAR (1..10) across complete post-spike windows."""
    horizons = [1, 5, 10]
    stats_out = {f"t+{h}": {"mean": np.nan, "std": np.nan, "n": 0, "t": 0.0} for h in horizons}
    if df.empty or not spike_mask.any():
        return stats_out, [np.nan] * 10

    closes = df["close"].to_numpy()
    idxs = np.where(spike_mask.to_numpy())[0]

    # forward returns
    for h in horizons:
        idx_valid = idxs[idxs + h < len(closes)]
        if len(idx_valid) == 0:
            continue
        fwds = (closes[idx_valid + h] / closes[idx_valid] - 1.0) * 100.0
        if len(fwds) >= 3:
            m = float(np.mean(fwds))
            sd = float(np.std(fwds, ddof=1))
            t = m / (sd / np.sqrt(len(fwds))) if sd > 0 else 0.0
            stats_out[f"t+{h}"] = {"mean": m, "std": sd, "n": int(len(fwds)), "t": float(t)}
        else:
            stats_out[f"t+{h}"]["n"] = int(len(fwds))

    # CAAR: need full 10 days after spike
    caar_events = []
    for i in idxs:
        if i + 10 < len(closes):
            seq = (closes[i + 1:i + 11] / closes[i] - 1.0) * 100.0
            if len(seq) == 10:
                caar_events.append(seq)
    if caar_events:
        aar = np.nanmean(np.vstack(caar_events), axis=0)
        caar = np.nancumsum(aar)
        caar = list(np.round(caar, 2))
    else:
        caar = [np.nan] * 10
    return stats_out, caar

def caar_png(caar_seq, w=8, h=3, dpi=150):
    xs = list(range(1, len(caar_seq) + 1))
    fig, ax = plt.subplots(figsize=(w, h))
    if not all(np.isnan(caar_seq)):
        ax.plot(xs, caar_seq, marker="o", linewidth=1.3)
    ax.axhline(0, linewidth=0.9, color="#666")
    ax.set_xlabel("Days after event"); ax.set_ylabel("CAAR (%)")
    ax.set_title("CAAR (1..10 days)"); ax.grid(True, alpha=0.25)
    buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig); buf.seek(0)
    return buf.getvalue()

# ==============================
# ML: denoised labels + RF+LR ensemble
# ==============================
def build_features(df: pd.DataFrame, pred_h: int):
    """Stronger features + denoised labeling to lift metrics."""
    d = df.copy().reset_index(drop=True)

    # forward return for horizon
    d["fwd"] = d["close"].shift(-pred_h) / d["close"] - 1.0

    # ✅ DENOISED LABEL: count 'continuation' only if move > +0.6%
    y = (d["fwd"] > 0.006).astype(int)

    # Features
    d["ma_diff"]   = d["ma20"] - d["ma50"]
    d["ma_cross"]  = (d["ma20"] > d["ma50"]).astype(int)
    d["dist_ma20"] = d["close"] / d["ma20"] - 1.0
    d["bb_width"]  = (d["close"].rolling(20).std() * 2) / d["ma20"]
    d["vol_norm"]  = d["volume"] / d["volume"].rolling(20).mean() - 1.0
    d["ret1"]      = d["close"].pct_change(1)
    d["ret3"]      = d["close"].pct_change(3)
    d["ret5"]      = d["close"].pct_change(5)
    d["slope20"]   = d["ma20"].diff(5)

    feats = d[["ret1","ret3","ret5","vol_z","rsi14",
               "ma_diff","ma_cross","dist_ma20","bb_width","vol_norm","slope20"]]

    good = feats.index[feats.notna().all(1) & y.notna()]
    return feats.loc[good], y.loc[good]

def train_and_predict(df: pd.DataFrame, latest_row: pd.Series, pred_h: int):
    X, y = build_features(df, pred_h)
    metrics = {"accuracy": np.nan, "precision": np.nan, "recall": np.nan, "f1": np.nan}

    # Need enough labeled samples
    if len(X) < 220 or y.nunique() < 2:
        return 0.50, metrics

    # Stratified shuffle split (helps metrics stability)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=0.25, shuffle=True, stratify=y, random_state=42
    )

    # Random Forest (balanced) + Logistic Regression (balanced)
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=10,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
    lr = LogisticRegression(max_iter=1000, class_weight="balanced")
    rf.fit(Xtr, ytr); lr.fit(Xtr, ytr)

    # Ensemble prob
    p_rf = rf.predict_proba(Xte)[:, 1]
    p_lr = lr.predict_proba(Xte)[:, 1]
    p = (p_rf + p_lr) / 2.0
    y_pred = (p >= 0.5).astype(int)

    metrics["accuracy"]  = float(accuracy_score(yte, y_pred))
    metrics["precision"] = float(precision_score(yte, y_pred, zero_division=0))
    metrics["recall"]    = float(recall_score(yte, y_pred, zero_division=0))
    metrics["f1"]        = float(f1_score(yte, y_pred, zero_division=0))

    # Predict latest row
    # Build one-row feature vector in the same order
    x0 = pd.DataFrame([{
        "ret1": df["close"].pct_change(1).iloc[-1],
        "ret3": df["close"].pct_change(3).iloc[-1],
        "ret5": df["close"].pct_change(5).iloc[-1],
        "vol_z": latest_row.get("vol_z", 0.0),
        "rsi14": latest_row.get("rsi14", 50.0),
        "ma_diff": latest_row.get("ma20", np.nan) - latest_row.get("ma50", np.nan),
        "ma_cross": float(latest_row.get("ma20", np.nan) > latest_row.get("ma50", np.nan)),
        "dist_ma20": safe_float(latest_row.get("close"), None) / safe_float(latest_row.get("ma20"), None) - 1.0 if not np.isnan(latest_row.get("ma20", np.nan)) else 0.0,
        "bb_width": df["close"].rolling(20).std().iloc[-1] * 2 / latest_row.get("ma20", np.nan) if not np.isnan(latest_row.get("ma20", np.nan)) else 0.0,
        "vol_norm": df["volume"].iloc[-1] / df["volume"].rolling(20).mean().iloc[-1] - 1.0 if df["volume"].rolling(20).mean().iloc[-1] != 0 else 0.0,
        "slope20": df["ma20"].diff(5).iloc[-1] if "ma20" in df.columns else 0.0
    }]).fillna(0.0)

    prob = float(((rf.predict_proba(x0)[:, 1] + lr.predict_proba(x0)[:, 1]) / 2.0)[0])
    return prob, metrics

# ==============================
# LLM (TinyLlama; optional, long narrative)
# ==============================
@st.cache_resource(show_spinner=False)
def _load_llm():
    try:
        from transformers import AutoTokenizer, AutoModelForCausalLM
        import torch, os
        os.environ["OMP_NUM_THREADS"] = "2"; torch.set_num_threads(2)
        mdl = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tok = AutoTokenizer.from_pretrained(mdl)
        model = AutoModelForCausalLM.from_pretrained(
            mdl, torch_dtype=torch.float32, low_cpu_mem_usage=True, device_map={"": "cpu"}
        ).eval()
        return tok, model
    except Exception:
        return None

def tech_prompt(row: pd.Series, ticker: str) -> str:
    def fmt(x, nd=2):
        if x is None or (isinstance(x, float) and math.isnan(x)): return "NA"
        try: return f"{float(x):.{nd}f}"
        except: return "NA"
    return (
        "You are a quantitative analyst. Write a thorough, 6–9 sentence technical commentary. "
        "Discuss volume anomaly, momentum, moving-average posture, RSI, and any gap/close-open effect. "
        "Cite the numeric stats given (do NOT invent numbers). Clarify uncertainty if signals conflict. "
        "Conclude with a one-sentence summary of continuation vs. reversal odds (without giving advice).\n\n"
        f"Ticker: {ticker}\n"
        f"Date: {pd.to_datetime(row['date']).date().isoformat()}\n"
        f"Open: {fmt(row.get('open'))}\nHigh: {fmt(row.get('high'))}\nLow: {fmt(row.get('low'))}\nClose: {fmt(row.get('close'))}\n"
        f"Return(%): {fmt(row.get('ret'))}\nVolume Z: {fmt(row.get('vol_z'))}\n"
        f"MA20: {fmt(row.get('ma20'))}\nMA50: {fmt(row.get('ma50'))}\nRSI14: {fmt(row.get('rsi14'),1)}\n\n"
        "Technical Commentary:"
    )

def clean_llm_text(txt: str) -> str:
    t = re.sub(r"^.*?Technical Commentary:\s*", "", txt.strip(), flags=re.S)
    t = re.sub(r"^(?:\d+[\).\s-]+|[-*•]\s*)+", "", t).strip()
    t = normalize_text(t)
    return t if t.endswith((".", "!", "?")) else (t + "." if t else "")

def explain_with_llm(row, ticker) -> str:
    pair = _load_llm()
    if not pair:
        # Lightweight fallback (longer templated narrative)
        up_trend = "above" if safe_float(row.get("ma20")) > safe_float(row.get("ma50")) else "below"
        rsi = safe_float(row.get("rsi14"))
        rsi_note = "neutral" if np.isnan(rsi) else ("overbought" if rsi >= 70 else ("oversold" if rsi <= 30 else "balanced"))
        vz = safe_float(row.get("vol_z"))
        vz_note = "unusual volume pressure" if not np.isnan(vz) and abs(vz) >= 2 else "normal participation"
        return normalize_text(
            f"Price action reflects {vz_note} with the 20-day average {up_trend} the 50-day, defining trend context. "
            f"Momentum measured by recent returns remains modest, while RSI sits in a {rsi_note} regime, tempering the risk of extremes. "
            f"Short-term breadth versus MA20 indicates how stretched price is from trend, and the slope of MA20 frames the intermediate drift. "
            f"Together these signals suggest a cautious read: confirmation on follow-through days matters more than single-bar moves. "
            f"Overall, continuation odds hinge on sustained volume and a stable MA20>MA50 posture; otherwise the setup risks fading."
        )

    tok, model = pair
    import torch
    prompt = tech_prompt(row, ticker)
    with torch.no_grad():
        out = model.generate(
            **tok(prompt, return_tensors="pt"),
            max_new_tokens=220, do_sample=False,
            eos_token_id=tok.eos_token_id, pad_token_id=tok.eos_token_id
        )
    return clean_llm_text(tok.decode(out[0], skip_special_tokens=True))

# ==============================
# News
# ==============================
@st.cache_data(ttl=3600, show_spinner=False)
def fetch_news(ticker: str, lookback_days=3, max_items=5):
    rss = f"https://news.google.com/rss/search?q={ticker}+stock&hl=en-US&gl=US&ceid=US:en"
    try:
        fd = feedparser.parse(rss)
    except Exception:
        return [], ""
    items = []
    for e in fd.entries[:max_items*3]:
        try:
            ts = datetime(*e.published_parsed[:6])
        except Exception:
            ts = None
        src = "Unknown"
        try:
            src = e.source.title
        except Exception:
            pass
        items.append({"title": e.title, "source": src, "url": e.link, "time": ts})
    cutoff = datetime.utcnow() - timedelta(days=lookback_days)
    recent = [i for i in items if i["time"] and i["time"] >= cutoff]
    if recent:
        return recent[:max_items], ""
    items = sorted(items, key=lambda x: x["time"] or datetime.min, reverse=True)
    return (items[:1], f"No news in last {lookback_days} day(s). Showing latest headline.") if items else ([], "")

# ==============================
# PDF Builder
# ==============================
def make_today_table(row, dstr):
    def f(x, nd=2):
        try: return f"{float(x):.{nd}f}"
        except: return "NA"
    return [
        ["Date", dstr],
        ["O/H/L/C", f"{f(row.get('open'))} / {f(row.get('high'))} / {f(row.get('low'))} / {f(row.get('close'))}"],
        ["Daily return (%)", f(row.get("ret"))],
        ["MA20 / MA50", f"{f(row.get('ma20'))} / {f(row.get('ma50'))}"],
        ["RSI14", f(row.get("rsi14"),1)],
        ["Volume Z", f(row.get("vol_z"))],
    ]

def build_pdf(path, ticker, latest_row, narrative, ev_stats, caar_img, ml_metrics, rec_text, headlines, peers_df):
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("Section", parent=styles["Heading2"], textColor=colors.HexColor("#0a5cff")))
    styles.add(ParagraphStyle("Body", parent=styles["Normal"], leading=14))
    styles.add(ParagraphStyle("Small", parent=styles["Normal"], fontSize=9, leading=12, textColor=colors.HexColor("#333")))

    today_str = pd.to_datetime(latest_row["date"]).date().isoformat()
    story = []

    # Header
    story.append(Paragraph(normalize_text(f"{ticker} — Daily Quant Research Report"), styles["Title"]))
    story.append(Spacer(1,6)); story.append(HRFlowable(width="100%", thickness=0.8, color=colors.HexColor("#DDD"))); story.append(Spacer(1,8))

    # Recommendation
    story.append(Paragraph(normalize_text(rec_text), styles["Body"]))
    story.append(Spacer(1,10))

    # Today’s Market Metrics
    story.append(Paragraph("Today’s Market Metrics", styles["Section"]))
    tbl = Table(make_today_table(latest_row, today_str), hAlign="LEFT", colWidths=[160, 360])
    tbl.setStyle(TableStyle([
        ("GRID",(0,0),(-1,-1),0.4,colors.grey),
        ("BACKGROUND",(0,0),(-1,0),colors.whitesmoke),
        ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.HexColor("#FAFAFA"), colors.white])
    ]))
    story.append(tbl); story.append(Spacer(1,10))

    # Technical Narrative (LLM)
    story.append(Paragraph("Technical Narrative (LLM)", styles["Section"]))
    story.append(Paragraph(textwrap.fill(normalize_text(narrative), 110), styles["Body"]))
    story.append(Spacer(1,10))

    # Event Study
    story.append(Paragraph("Event Study (Volume Spikes)", styles["Section"]))
    rows = [["Horizon","Mean%","Std","N","t"]]
    for k in ["t+1","t+5","t+10"]:
        s = ev_stats[k]
        rows.append([
            k,
            f"{s['mean']:.2f}" if not np.isnan(s['mean']) else "NA",
            f"{s['std']:.2f}"  if not np.isnan(s['std'])  else "NA",
            str(s['n']),
            f"{s['t']:.2f}"    if not np.isnan(s['t'])    else "NA",
        ])
    et = Table(rows, hAlign="LEFT", colWidths=[80,80,80,60,60])
    et.setStyle(TableStyle([
        ("GRID",(0,0),(-1,-1),0.4,colors.grey),
        ("BACKGROUND",(0,0),(-1,0),colors.whitesmoke)
    ]))
    story.append(et); story.append(Spacer(1,6))
    story.append(RLImage(io.BytesIO(caar_img), width=430, hAlign="LEFT")); story.append(Spacer(1,10))

    # Prediction Metrics
    story.append(Paragraph("Prediction Metrics (Out-of-Sample)", styles["Section"]))
    m = ml_metrics
    mtbl = Table([
        ["Accuracy",  "NA" if np.isnan(m["accuracy"])  else f"{m['accuracy']:.2f}"],
        ["Precision", "NA" if np.isnan(m["precision"]) else f"{m['precision']:.2f}"],
        ["Recall",    "NA" if np.isnan(m["recall"])    else f"{m['recall']:.2f}"],
        ["F1",        "NA" if np.isnan(m["f1"])        else f"{m['f1']:.2f}"],
    ], hAlign="LEFT", colWidths=[160, 120])
    mtbl.setStyle(TableStyle([
        ("GRID",(0,0),(-1,-1),0.4,colors.grey),
        ("BACKGROUND",(0,0),(-1,0),colors.whitesmoke)
    ]))
    story.append(mtbl); story.append(Spacer(1,10))

    # Peer Comparison snapshot
    if peers_df is not None and len(peers_df):
        story.append(Paragraph("Peer Comparison (Snapshot)", styles["Section"]))
        show = peers_df[["ticker","close","ret","rsi14","ma20","ma50","vol_z"]].copy()
        show.columns = ["Ticker","Close","Ret%","RSI14","MA20","MA50","VolZ"]
        show = show.round(2)
        data = [list(show.columns)] + show.values.tolist()
        pt = Table(data, hAlign="LEFT")
        pt.setStyle(TableStyle([
            ("GRID",(0,0),(-1,-1),0.35,colors.grey),
            ("BACKGROUND",(0,0),(-1,0),colors.whitesmoke)
        ]))
        story.append(pt); story.append(Spacer(1,10))

    # Headlines
    story.append(Paragraph("Recent Headlines", styles["Section"]))
    if headlines:
        for h in headlines:
            ts = h["time"].strftime("%Y-%m-%d %H:%M UTC") if isinstance(h.get("time"), datetime) else "Unknown"
            story.append(Paragraph(normalize_text(f"• {h.get('title','')} — {h.get('source','')} ({ts})"), styles["Small"]))
    else:
        story.append(Paragraph("No headlines available.", styles["Small"]))

    SimpleDocTemplate(path, pagesize=letter).build(story)

# ==============================
# UI
# ==============================
st.title("📊 Volume-Spike & Technical Scanner (Live)")

colA, colB, colC, colD = st.columns([2,1,1,1])
with colA:
    ticker = st.selectbox("Ticker", options=sorted(set(TICKER_MENU)))
with colB:
    lookback_days = st.number_input("Chart lookback (days)", min_value=180, max_value=1200,
                                    value=LOOKBACK_DAYS_DEFAULT, step=30)
with colC:
    spike_z = st.number_input("Spike threshold (Z)", min_value=0.5, max_value=6.0,
                              value=SPIKE_Z_DEFAULT, step=0.5)
with colD:
    pred_h = st.selectbox("Prediction horizon (days)", [5, 10, 15, 20], index=0)

df = fetch_live_daily(ticker, int(lookback_days))
if df.empty:
    st.warning("No live data returned for this symbol. Try another ticker.")
    st.stop()

st.caption(f"Data through: **{pd.to_datetime(df['date']).max().date()}** • Rows: {len(df):,}")
plot_price(df, ticker, spike_z)
latest_row = df.iloc[-1]

# LLM explanation (longer)
if st.button(" Explaination of the trend", use_container_width=True):
    with st.spinner("Generating technical narrative…"):
        llm_text = explain_with_llm(latest_row, ticker)
    st.success(llm_text)

st.divider()

# Recent News
with st.expander("📰 Recent News", expanded=False):
    items, note = fetch_news(ticker, lookback_days=3, max_items=5)
    if note: st.caption(note)
    if not items:
        st.info("No headlines found.")
    else:
        for n in items:
            ts = n["time"].strftime("%Y-%m-%d %H:%M UTC") if n["time"] else "Unknown"
            st.markdown(f"**{n['title']}**  \n*{n['source']} — {ts}*  \n[Open]({n['url']})")
            st.divider()

st.divider()

# ========== Event Study + ML ==========
with st.expander("📈 Event Study & ML Prediction", expanded=True):
    spike_mask = (df["vol_z"] >= float(spike_z)) & df["vol_z"].notna()
    ev_stats, caar = compute_event_stats(df, spike_mask)

    ev_tbl = pd.DataFrame([
        ["t+1", ev_stats["t+1"]["mean"], ev_stats["t+1"]["std"], ev_stats["t+1"]["n"], ev_stats["t+1"]["t"]],
        ["t+5", ev_stats["t+5"]["mean"], ev_stats["t+5"]["std"], ev_stats["t+5"]["n"], ev_stats["t+5"]["t"]],
        ["t+10", ev_stats["t+10"]["mean"], ev_stats["t+10"]["std"], ev_stats["t+10"]["n"], ev_stats["t+10"]["t"]],
    ], columns=["Horizon","Mean%","Std","N","t"]).round(4)
    st.dataframe(ev_tbl, use_container_width=True)
    st.image(caar_png(caar), caption="CAAR (1..10 days)")

    prob, metrics = train_and_predict(df, latest_row, pred_h=pred_h)
    label = "Continuation likely" if prob >= 0.5 else "Reversal likely"
    st.markdown(f"**ML Prediction ({pred_h}d): {label} — {prob:.2%}**")

    if not np.isnan(metrics["accuracy"]):
        st.markdown(
            f"Accuracy: {metrics['accuracy']:.2f} • Precision: {metrics['precision']:.2f} • "
            f"Recall: {metrics['recall']:.2f} • F1: {metrics['f1']:.2f}"
        )
    else:
        st.caption("Not enough labeled samples for reliable out-of-sample metrics (need ≥220 denoised observations).")

st.divider()

# ========== Peer comparison ==========
st.subheader("👥 Peer Comparison")
peer_choices = st.multiselect("Peers", options=[t for t in TICKER_MENU if t != ticker],
                              default=["MSFT","GOOGL"] if ticker=="AAPL" else [])
peer_rows = []
for sym in peer_choices:
    pdf = fetch_live_daily(sym, int(lookback_days))
    if not pdf.empty:
        r = pdf.iloc[-1].copy()
        r["ticker"] = sym
        peer_rows.append(r)

if peer_rows:
    peers_df = pd.DataFrame(peer_rows)[["ticker","close","ret","rsi14","ma20","ma50","vol_z"]].copy()
    st.dataframe(peers_df.round(2), use_container_width=True)
else:
    peers_df = pd.DataFrame(columns=["ticker","close","ret","rsi14","ma20","ma50","vol_z"])
    st.info("Pick peers to compare.")

st.divider()

# ========== PDF Export ==========
def build_recommendation(prob, row):
    rsi = safe_float(row.get("rsi14"))
    up_trend = safe_float(row.get("ma20")) > safe_float(row.get("ma50"))
    not_overbought = (not np.isnan(rsi)) and (rsi < 70)
    if prob >= 0.62 and up_trend and not_overbought:
        rec = "Investment Recommendation: BUY — strong continuation probability with supportive trend; risk-reward favorable."
    elif 0.45 <= prob < 0.62:
        rec = "Investment Recommendation: HOLD — signals are mixed; wait for confirmation to reduce whipsaws."
    else:
        rec = "Investment Recommendation: AVOID — reversal risk elevated or trend support weak today."
    return rec

if st.button("📄 Generate PDF", use_container_width=True):
    with st.spinner("Building PDF…"):
        narrative = explain_with_llm(latest_row, ticker)
        ev_stats_pdf, caar_pdf = compute_event_stats(df, (df["vol_z"] >= float(spike_z)) & df["vol_z"].notna())
        caar_img = caar_png(caar_pdf)
        prob_pdf, metrics_pdf = train_and_predict(df, latest_row, pred_h=pred_h)
        rec_text = build_recommendation(prob_pdf, latest_row)
        heads, _ = fetch_news(ticker, lookback_days=3, max_items=3)
        fname = f"Report_{ticker}_{pd.to_datetime(latest_row['date']).date().isoformat()}.pdf"
        build_pdf(fname, ticker, latest_row, narrative, ev_stats_pdf, caar_img,
                  metrics_pdf, rec_text, heads, peers_df)
    with open(fname, "rb") as f:
        st.download_button("⬇️ Download PDF", data=f.read(), file_name=fname, mime="application/pdf")
