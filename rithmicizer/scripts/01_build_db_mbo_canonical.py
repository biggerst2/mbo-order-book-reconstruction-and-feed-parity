import argparse
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rithmicizer_io import load_databento_mbo, write_canonical_frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--symbol")
    parser.add_argument("--start-ts")
    parser.add_argument("--end-ts")
    args = parser.parse_args()

    frame = load_databento_mbo(
        Path(args.input),
        symbol=args.symbol,
        start_ts=args.start_ts,
        end_ts=args.end_ts,
    )
    output = write_canonical_frame(frame, args.output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
