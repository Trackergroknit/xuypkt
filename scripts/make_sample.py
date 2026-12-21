"""Generate the bundled synthetic sample dataset (small, offline demo)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from factorfoundry.data.store import generate_synthetic, save_panels  # noqa: E402


def main():
    panels = generate_synthetic(n_symbols=60, n_days=520, seed=42)
    out = Path(__file__).resolve().parents[1] / "data" / "sample" / "synthetic_sample.parquet"
    df = save_panels(panels, out)
    print(f"sample: {len(df)} rows, {df['symbol'].nunique()} symbols, "
          f"{df['date'].nunique()} dates -> {out}")


if __name__ == "__main__":
    main()
