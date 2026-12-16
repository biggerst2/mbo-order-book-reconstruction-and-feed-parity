import argparse
from pathlib import Path
import sys

import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features.feature_runner import generate_feature_frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--feature-config", required=False)
    parser.add_argument("--timestamp-field", default="ts_event_ns")
    parser.add_argument("--bin-size", default="1s")
    args = parser.parse_args()

    if args.feature_config:
        with open(args.feature_config, "r", encoding="utf-8") as handle:
            yaml.safe_load(handle)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(input_dir.glob("*.parquet")):
        events = pd.read_parquet(path)
        features = generate_feature_frame(events, timestamp_field=args.timestamp_field, bin_size=args.bin_size)
        out_path = output_dir / path.name
        features.to_parquet(out_path, index=False)
        print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
