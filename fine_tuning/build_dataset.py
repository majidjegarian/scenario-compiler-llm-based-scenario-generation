"""Build Alpaca-style instruction datasets from the annotated scenarios.

Expected layout, one triple per scenario with the same base name:
  <root>/description/<name>.txt   concrete scenario in natural language
  <root>/xosc/<name>.xosc         OpenSCENARIO file
  <root>/xodr/<name>.xodr         OpenDRIVE file

Writes <out>/xosc_dataset.{json,csv} and <out>/xodr_dataset.{json,csv} with rows
{instruction, input, output}, the format of torchtune's alpaca_dataset.

  python -m fine_tuning.build_dataset data/annotated-dataset data/datasets
"""

import argparse
import csv
import json
import sys
from pathlib import Path

TARGETS = ("xosc", "xodr")
# Kept verbatim: the fine-tuned models were trained with this wording.
INSTRUCTION = "give me the OpenScenario (.{ext}) file based on the given description."


def missing_files(root):
    """Descriptions without a matching .xosc or .xodr file."""
    root = Path(root)
    missing = []
    for description in sorted((root / "description").glob("*.txt")):
        for ext in TARGETS:
            target = root / ext / f"{description.stem}.{ext}"
            if not target.is_file():
                missing.append(str(target))
    return missing


def build_rows(root, ext, limit=None):
    root = Path(root)
    rows = []
    for description in sorted((root / "description").glob("*.txt")):
        rows.append(
            {
                "instruction": INSTRUCTION.format(ext=ext),
                "input": description.read_text(encoding="utf-8"),
                "output": (root / ext / f"{description.stem}.{ext}").read_text(encoding="utf-8"),
            }
        )
    return rows[:limit] if limit else rows


def write(rows, path_stem, formats):
    if "json" in formats:
        with open(f"{path_stem}.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=4, ensure_ascii=False)
    if "csv" in formats:
        with open(f"{path_stem}.csv", "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["instruction", "input", "output"], quoting=csv.QUOTE_ALL)
            writer.writeheader()
            writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", help="folder with description/, xosc/ and xodr/")
    parser.add_argument("out", help="output folder")
    parser.add_argument("--formats", nargs="+", choices=["json", "csv"], default=["json", "csv"])
    parser.add_argument("--limit", type=int, help="keep only the first N rows, for quick test runs")
    args = parser.parse_args()

    missing = missing_files(args.root)
    if missing:
        sys.exit("missing files:\n" + "\n".join(missing))
    Path(args.out).mkdir(parents=True, exist_ok=True)
    for ext in TARGETS:
        rows = build_rows(args.root, ext, args.limit)
        write(rows, Path(args.out) / f"{ext}_dataset", args.formats)
        print(f"{ext}: {len(rows)} rows")


if __name__ == "__main__":
    main()
