import argparse
from pathlib import Path
import sys

import pandas as pd
import yaml

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from aggregation.mode_registry import build_mode_runner


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--modes-config", required=True)
    parser.add_argument("--timestamp-field", default="ts_event_ns")
    args = parser.parse_args()

    events = pd.read_parquet(args.input)
    with open(args.modes_config, "r", encoding="utf-8") as handle:
        modes = yaml.safe_load(handle)["modes"]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for mode_name, config in modes.items():
        runner = build_mode_runner(config)
        out = runner(events, timestamp_field=args.timestamp_field)
        path = output_dir / f"{mode_name}.parquet"
        out.to_parquet(path, index=False)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
