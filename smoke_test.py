#!/usr/bin/env python3
"""Light smoke test for formula and parser path."""
from pathlib import Path
import pandas as pd
from indices_calculator import compute_base_indices, add_technical_indicators

ROOT = Path(__file__).resolve().parent


def main() -> int:
    sample = ROOT / "examples" / "sample_academic_field.csv"
    df = pd.read_csv(sample)
    df["date"] = pd.to_datetime(df["date"])
    out = compute_base_indices(df)
    required = ["NQ", "DJ", "CPH", "AVI", "AMI", "AFGI", "total", "open", "high", "low", "close"]
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise RuntimeError(f"Missing computed columns: {missing}")
    out = add_technical_indicators(out, ["SMA20", "EMA12", "MACD", "RSI", "BB"])
    for col in ["SMA20", "EMA12", "MACD", "RSI", "BB_upper", "BB_mid", "BB_lower"]:
        if col not in out.columns:
            raise RuntimeError(f"Missing technical indicator: {col}")
    print("Academic Stock Market smoke test passed.")
    print(out[["date", "NQ", "DJ", "CPH", "total"]].tail(1).to_string(index=False))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
