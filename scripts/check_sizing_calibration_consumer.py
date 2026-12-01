"""Print the in-process sizing calibration check for this checkout or release."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tier0_sota.calibration import startup_check  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--expected-generator-code-digest")
    parser.add_argument("--release-root", type=Path, default=ROOT)
    args = parser.parse_args()
    print(
        json.dumps(
            startup_check(
                args.manifest_dir,
                args.expected_sha256,
                expected_generator_code_digest=args.expected_generator_code_digest,
                release_root=args.release_root,
            ),
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
