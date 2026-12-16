from __future__ import annotations

import argparse
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from compare.feature_source_matrix import build_feature_source_matrix


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(SCRIPT_DIR.parent / "reports" / "feature_source_matrix.csv"),
    )
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    frame = build_feature_source_matrix()
    frame.to_csv(out_path, index=False)
    print(f"wrote {out_path} ({len(frame)} rows)")


if __name__ == "__main__":
    main()
