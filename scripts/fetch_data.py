# free signals: https://194-242-56-10.sslip.io/m/gh
"""Fetch A-share daily bars (default: CSI 300) into data/raw/*.parquet."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from factorfoundry.data.source import load_or_fetch  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Fetch index constituents' daily bars via akshare")
    ap.add_argument("--index", default="000300", help="index code, default 000300 (CSI 300)")
    ap.add_argument("--start", default="20220101")
    ap.add_argument("--end", default="20261031")
    ap.add_argument("--out", default="data/raw/ashare_csi300.parquet")
    ap.add_argument("--max-symbols", type=int, default=None,
                    help="cap the number of constituents (for quick tests)")
    args = ap.parse_args()

    long_df = load_or_fetch(args.out, index=args.index, start=args.start,
                            end=args.end, max_symbols=args.max_symbols)
    n_syms = long_df["symbol"].nunique()
    n_days = long_df["date"].nunique()
    print(f"done: {len(long_df)} rows, {n_syms} symbols, {n_days} dates -> {args.out}")


if __name__ == "__main__":
    main()
