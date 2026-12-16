from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compare.effective_spread_variants import compare_es_variants


def _discover_candidate_mid_cols(frame: pd.DataFrame) -> list[str]:
    return [column for column in frame.columns if column.endswith("_mid")]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-parquet", required=True)
    parser.add_argument("--candidate-parquet", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--reference-mid-cols", nargs="+", default=["pre_mid", "cluster_pre_mid", "stable_mid"])
    parser.add_argument("--candidate-mid-cols", nargs="*")
    parser.add_argument("--bucket-ms", type=int, default=1000)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    reference = pd.read_parquet(args.reference_parquet)
    candidate = pd.read_parquet(args.candidate_parquet)
    candidate_mid_cols = args.candidate_mid_cols or _discover_candidate_mid_cols(candidate)
    summary = compare_es_variants(
        reference,
        candidate,
        reference_mid_cols=args.reference_mid_cols,
        candidate_mid_cols=candidate_mid_cols,
        bucket_ms=args.bucket_ms,
    ).sort_values(["effective_spread_corr", "effective_spread_mae"], ascending=[False, True]).reset_index(drop=True)

    summary.to_csv(out_dir / "effective_spread_variant_summary.csv", index=False)
    if len(summary):
        summary.head(1).to_json(out_dir / "selected_effective_spread_variant.json", orient="records", indent=2)
    print(summary.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
