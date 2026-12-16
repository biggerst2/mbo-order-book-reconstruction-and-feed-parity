"""Multi-day parity pipeline CLI.

Reads a YAML manifest describing one or more trading days (DBN + Rithmic
shadow paths), builds the canonical/events/features artefacts for each day
idempotently, and finally emits the consolidated audit (same format as
``scripts/14_fill_stream_parity_audit.py``).

Usage:
    python scripts/15_multi_day_pipeline.py \
      --manifest config/parity_days.example.yaml \
      --output-dir reports/fill_stream_parity_multiday

Flags:
    --rebuild          Force rebuild of every stage, even if outputs exist.
    --audit-only       Skip pipeline stages and just re-run the audit.
    --only-day DATE    Restrict to one date (repeat for multi-select).
    --no-audit         Build artefacts but skip the audit step.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
SRC_DIR = SCRIPT_DIR.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from pipeline.multi_day import (
    audit_manifest,
    load_manifest,
    run_manifest,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True, help="Directory for audit outputs")
    parser.add_argument(
        "--data-root",
        default=str(SCRIPT_DIR.parent),
        help="Root used to resolve relative paths in the manifest "
             "(default: the rithmicizer repo root)",
    )
    parser.add_argument("--rebuild", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--no-audit", action="store_true")
    parser.add_argument(
        "--only-day", action="append", default=[],
        help="Restrict to the given date (repeat for multiple)."
    )
    parser.add_argument("--thresholds-json")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    manifest = load_manifest(args.manifest)
    data_root = Path(args.data_root)
    only_days = set(args.only_day) if args.only_day else None

    if not args.audit_only:
        statuses = run_manifest(
            manifest,
            data_root=data_root,
            rebuild=args.rebuild,
            only_days=only_days,
            verbose=not args.quiet,
        )
        if not args.quiet:
            for date, status in statuses.items():
                print(f"=== {date} ===")
                for s in status:
                    print(f"  {s}")

    if args.no_audit:
        return

    thresholds = None
    if args.thresholds_json:
        thresholds = json.loads(Path(args.thresholds_json).read_text(encoding="utf-8"))

    paths = audit_manifest(
        manifest,
        data_root=data_root,
        output_dir=args.output_dir,
        thresholds=thresholds,
        only_days=only_days,
    )
    for name, p in paths.items():
        print(f"wrote {name}: {p}")


if __name__ == "__main__":
    main()
