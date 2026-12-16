"""Download and checksum-verify the public benchmark datasets.

Raw archives land in ``data/raw/<dataset>/`` (gitignored). Checksums are
pinned in ``mleval.datasets.SPECS``; a changed upstream file fails loudly.

Usage:
    python scripts/download_data.py [--dataset credit_card|german_credit|all]
                                    [--force]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mleval.datasets import SPECS, download_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", choices=[*SPECS, "all"], default="all",
        help="which dataset to download (default: all)",
    )
    parser.add_argument(
        "--force", action="store_true",
        help="re-download and re-extract even if files already exist",
    )
    args = parser.parse_args()

    keys = list(SPECS) if args.dataset == "all" else [args.dataset]
    for key in keys:
        path = download_dataset(key, force=args.force)
        spec = SPECS[key]
        print(f"{key}: {path.relative_to(ROOT)}")
        print(f"  source: {spec.landing_url}")
        print(f"  sha256 verified: {spec.sha256}")


if __name__ == "__main__":
    main()
