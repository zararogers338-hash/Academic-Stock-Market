#!/usr/bin/env python3
"""Basic repository self-check for Academic Stock Market."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
REQUIRED = [
    "main.py",
    "data_parser.py",
    "indices_calculator.py",
    "predictor.py",
    "advanced_predictor.py",
    "ai_engine.py",
    "unified_output.py",
    "system_health.py",
    "README.md",
    "requirements.txt",
    "docs/academic_stock_market_v5_manual.pdf",
    "examples/sample_academic_field.csv",
]

def main() -> int:
    missing = [p for p in REQUIRED if not (ROOT / p).exists()]
    if missing:
        print("Missing required files:")
        for p in missing:
            print(f" - {p}")
        return 1
    if sys.version_info < (3, 9):
        print("Python 3.9+ is recommended.")
        return 1
    print("Academic Stock Market self-check passed.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
