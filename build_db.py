# build_db.py
from pathlib import Path
import sqlite3
import numpy as np
import pandas as pd

# ---------- paths & table names ----------
CSV_PATH = Path("stocks_2019_2024_clean.csv")   # <— adjust if your file is named differently
DB_PATH  = Path("stocks.db")

PRICE_TABLE = "stock_prices"   # raw OHLCV
SIG_TABLE   = "signals"        # technical indicators

# ---------- helpers ----------
def rsi(series: pd.Series, n: int = 14) -> pd.Series:
    s = series.astype(float)
    delta = s.diff()
    gain = (delta.where(delta > 0, 0.0)).rolling(n, min_periods=n).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(n, min_periods=n).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def per_ticker(g: pd.DataFrame) -> pd.DataFrame:
    g = g.copy()
    g["ret"]   = g["close"].pct_change()
    g["ma20"]  = g["close"].rolling(20, min_periods=20).mean()
    g["ma50"]  = g["close"].rolling(50, min_periods=50).mean()
    g["rsi14"] = rsi(g["close"], 14)
    vol_roll   = g["volume"].rolling(30, min_periods=30)
    g["vol_z"] = (g["volume"] - vol_roll.mean()) / vol_roll.std(ddof=0)
    return g

# ---------- main ----------
def main():
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"CSV not found: {CSV_PATH.resolve()}")

    print(f"Reading CSV: {CSV_PATH.name}")
    usecols = ["Date", "Ticker", "Open", "High", "Low", "Close", "Volume"]
    dtypes  = {
        "Ticker": "string",
        "Open": "float64", "High": "float64", "Low": "float64", "Close": "float64",
        "Volume": "float64",
    }
    df = pd.read_csv(
        CSV_PATH,
        usecols=usecols,
        dtype=dtypes,
        parse_dates=["Date"],        # parse date column
        dayfirst=False,              # your file is MM/DD/YYYY
        engine="c",
        low_memory=False,
    )

    # Standardize columns & types
    df.columns = df.columns.str.strip()
    df.rename(columns=str.lower, inplace=True)  # date, ticker, open, high, low, close, volume
    df["ticker"] = df["ticker"].str.upper().astype("string")
    df = df.dropna(subset=["date", "ticker", "close"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Compute indicators per ticker
    print("Computing indicators (MA20/50, RSI14, daily return, 30d Volume Z-score)…")
    df = df.groupby("ticker", group_keys=False).apply(per_ticker)

    # Build two DataFrames
    price_cols = ["ticker", "date", "open", "high", "low", "close", "volume"]
    sig_cols   = ["ticker", "date", "close", "ma20", "ma50", "vol_z", "rsi14", "ret"]

    price_df = df[price_cols].copy()
    sig_df   = df[sig_cols].copy()

    # Normalize types for SQLite
    for _df in (price_df, sig_df):
        _df["date"] = pd.to_datetime(_df["date"], errors="coerce").dt.date.astype(str)
        _df["ticker"] = _df["ticker"].astype(str).str.strip().str.upper()
        num_cols = [c for c in _df.columns if c not in ("ticker", "date")]
        _df[num_cols] = _df[num_cols].apply(pd.to_numeric, errors="coerce")
        _df.replace([np.inf, -np.inf], np.nan, inplace=True)
        _df[:] = _df.where(pd.notnull(_df), None)

    # Write to SQLite (safe default, no method="multi")
    print(f"Writing SQLite DB -> {DB_PATH.resolve()}")
    with sqlite3.connect(DB_PATH) as con:
        price_df.to_sql(PRICE_TABLE, con, if_exists="replace", index=False)
        sig_df.to_sql(SIG_TABLE,   con, if_exists="replace", index=False)

        # Indexes for speed
        cur = con.cursor()
        cur.execute(f'CREATE INDEX IF NOT EXISTS idx_{PRICE_TABLE}_ticker_date ON {PRICE_TABLE}(ticker, date);')
        cur.execute(f'CREATE INDEX IF NOT EXISTS idx_{SIG_TABLE}_ticker_date   ON {SIG_TABLE}(ticker, date);')
        con.commit()

    # Quick stats
    with sqlite3.connect(DB_PATH) as con:
        c1 = con.execute(f"SELECT COUNT(*) FROM {PRICE_TABLE}").fetchone()[0]
        c2 = con.execute(f"SELECT COUNT(*) FROM {SIG_TABLE}").fetchone()[0]
        latest = con.execute(f"SELECT MAX(date) FROM {PRICE_TABLE}").fetchone()[0]
    print(f"✅ Done. Rows -> {PRICE_TABLE}: {c1:,} • {SIG_TABLE}: {c2:,} • Latest date: {latest}")

if __name__ == "__main__":
    main()
