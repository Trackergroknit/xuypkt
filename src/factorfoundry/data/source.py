# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""A-share data ingestion via akshare (lazy import; nothing here runs in tests).

Point-in-time notes
-------------------
* Prices are 涨跌幅-adjusted (``hfq``) so returns are continuous across
  corporate actions; volume/amount/turnover stay raw.
* The universe is the *current* CSI 300 membership, which introduces
  survivorship bias -- documented as a known limitation in the writeup.
  Fixing it requires a point-in-time membership history; see docs.
"""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import pandas as pd

_COLUMN_MAP = {
    "日期": "date", "开盘": "open", "收盘": "close", "最高": "high",
    "最低": "low", "成交量": "volume", "成交额": "amount", "换手率": "turnover",
}


def _ak():
    import akshare  # lazy: heavy import, network-bound
    return akshare


def fetch_index_constituents(index: str = "000300") -> List[str]:
    """Return constituent codes (6-digit strings) for an CSI index."""
    ak = _ak()
    try:
        df = ak.index_stock_cons_csindex(symbol=index)
        col = [c for c in df.columns if "成分券代码" in c][0]
        codes = df[col].astype(str).str.zfill(6).tolist()
    except Exception:
        df = ak.index_stock_cons(symbol=index)
        col = [c for c in df.columns if "品种代码" in c or "代码" in c][0]
        codes = df[col].astype(str).str.zfill(6).tolist()
    return sorted(set(codes))


def fetch_stock_daily(code: str, start: str, end: str, retries: int = 3) -> pd.DataFrame:
    """Daily bars for one stock, standardized columns, hfq-adjusted OHLC."""
    ak = _ak()
    last_err = None
    for attempt in range(retries):
        try:
            df = ak.stock_zh_a_hist(symbol=code, period="daily",
                                    start_date=start, end_date=end, adjust="hfq")
            if df is None or df.empty:
                return pd.DataFrame()
            df = df.rename(columns=_COLUMN_MAP)
            keep = [c for c in ["date", "open", "high", "low", "close",
                                "volume", "amount", "turnover"] if c in df.columns]
            df = df[keep].copy()
            df["date"] = pd.to_datetime(df["date"])
            for c in keep[1:]:
                df[c] = pd.to_numeric(df[c], errors="coerce")
            if "turnover" in df.columns:
                df["turnover"] = df["turnover"] / 100.0   # % -> fraction
            df["symbol"] = code
            return df
        except Exception as e:  # network hiccups: back off and retry
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    print(f"  [data] FAILED {code}: {last_err}")
    return pd.DataFrame()


def fetch_universe(codes: List[str], start: str, end: str,
                   max_workers: int = 4) -> pd.DataFrame:
    """Fetch all constituent bars concurrently into one long DataFrame."""
    out: List[pd.DataFrame] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(fetch_stock_daily, c, start, end): c for c in codes}
        for fut in as_completed(futs):
            df = fut.result()
            done += 1
            if not df.empty:
                out.append(df)
            if done % 25 == 0:
                print(f"  [data] fetched {done}/{len(codes)} codes, ok={len(out)}")
    if not out:
        raise RuntimeError("no data fetched -- check network access to eastmoney")
    long_df = pd.concat(out, ignore_index=True)
    return long_df.sort_values(["symbol", "date"]).reset_index(drop=True)


def load_or_fetch(parquet_path: str, index: str = "000300",
                  start: str = "20220101", end: str = "20261031",
                  max_symbols: Optional[int] = None) -> pd.DataFrame:
    """Use the cached parquet if present, else fetch + cache."""
    from pathlib import Path
    p = Path(parquet_path)
    if p.exists():
        print(f"  [data] using cache {p}")
        return pd.read_parquet(p)
    codes = fetch_index_constituents(index)
    if max_symbols:
        codes = codes[:max_symbols]
    print(f"  [data] fetching {len(codes)} constituents of {index}, {start}-{end}")
    long_df = fetch_universe(codes, start, end)
    p.parent.mkdir(parents=True, exist_ok=True)
    long_df.to_parquet(p, index=False)
    return long_df
