"""Inspect raw CSV and JSON files without cleaning or changing them."""

from pathlib import Path
import json
import sys

import pandas as pd


# Resolve paths from this script so it works from any current directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_PATH = PROJECT_ROOT / "reports" / "data_inspection.txt"


def read_csv_file(file_path: Path) -> pd.DataFrame:
    """Read one CSV file using UTF-8 with a BOM-safe fallback."""
    try:
        return pd.read_csv(file_path)
    except UnicodeDecodeError:
        # utf-8-sig reads normal UTF-8 and UTF-8 files that have a BOM.
        return pd.read_csv(file_path, encoding="utf-8-sig")


def read_json_file(file_path: Path) -> pd.DataFrame:
    """Read a JSON object, array, or JSON Lines file."""
    text = file_path.read_text(encoding="utf-8-sig")

    try:
        json_data = json.loads(text)
    except json.JSONDecodeError:
        # JSON Lines stores one JSON record on each line.
        records = [
            json.loads(line)
            for line in text.splitlines()
            if line.strip()
        ]
        return pd.DataFrame(records)

    # A single JSON object represents one record, so place it in a one-row table.
    if isinstance(json_data, dict):
        return pd.DataFrame([json_data])

    # A JSON array may contain one object per row.
    if isinstance(json_data, list):
        return pd.DataFrame(json_data)

    raise ValueError("JSON content must be an object, array, or JSON Lines records.")


def find_raw_files() -> list[Path]:
    """Return all CSV and JSON files below data/raw."""
    if not RAW_DATA_DIR.exists():
        return []

    return sorted(
        path
        for path in RAW_DATA_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in {".csv", ".json"}
    )


def inspect_dataframe(file_path: Path, dataframe: pd.DataFrame) -> list[str]:
    """Format the required inspection details for one dataframe."""
    relative_path = file_path.relative_to(PROJECT_ROOT)
    lines = [
        f"FILE: {relative_path.as_posix()}",
        f"ROW COUNT: {len(dataframe)}",
        "COLUMN NAMES:",
    ]

    if dataframe.columns.empty:
        lines.append("  (none)")
    else:
        lines.extend(f"  - {column}" for column in dataframe.columns)

    lines.append("DATA TYPES:")
    if dataframe.columns.empty:
        lines.append("  (none)")
    else:
        lines.extend(
            f"  - {column}: {dataframe[column].dtype}"
            for column in dataframe.columns
        )

    lines.append("MISSING VALUES:")
    if dataframe.columns.empty:
        lines.append("  (none)")
    else:
        lines.extend(
            f"  - {column}: {int(dataframe[column].isna().sum())}"
            for column in dataframe.columns
        )

    # keep='first' counts repeated rows after the first occurrence.
    duplicate_count = int(dataframe.duplicated(keep="first").sum())
    lines.append(f"DUPLICATE ROW COUNT (after the first occurrence): {duplicate_count}")

    lines.append("SAMPLE RECORDS (up to 5 rows):")
    if dataframe.empty:
        lines.append("  (no rows)")
    else:
        sample = dataframe.head(5).to_string(index=False)
        lines.extend(f"  {line}" for line in sample.splitlines())

    return lines


def extract_definition_summary(file_path: Path) -> list[str]:
    """Extract useful definition lines from README.md or questions.md."""
    text = file_path.read_text(encoding="utf-8-sig")
    non_empty_lines = [line.strip() for line in text.splitlines() if line.strip()]

    if not non_empty_lines:
        return ["  (file is empty)"]

    keywords = (
        "dataset",
        "data definition",
        "column",
        "field",
        "timestamp",
        "timezone",
        "order",
        "refund",
        "delivered",
        "delivery",
        "experiment",
        "free delivery",
        "late-night",
    )

    # Keep the first 25 lines, then add matching definition lines up to 60 lines.
    selected = non_empty_lines[:25]
    for line in non_empty_lines:
        lowered = line.lower()
        if any(keyword in lowered for keyword in keywords) and line not in selected:
            selected.append(line)
        if len(selected) >= 60:
            break

    return [f"  {line}" for line in selected]


def describe_definition_file(file_name: str) -> list[str]:
    """Check one definition file and return a readable report section."""
    file_path = RAW_DATA_DIR / file_name
    lines = [f"{file_name.upper()}:"]

    if not file_path.exists():
        lines.append("  NOT FOUND")
        return lines

    try:
        lines.extend(extract_definition_summary(file_path))
    except UnicodeDecodeError:
        lines.append("  ERROR: The file is not valid UTF-8 text.")
    except OSError as error:
        lines.append(f"  ERROR: Could not read the file: {error}")

    return lines


def build_report() -> str:
    """Create the complete inspection report as text."""
    report = [
        "ZIP PTO NIGHT OWL - DATA INSPECTION REPORT",
        "Generated by src/01_inspect_data.py",
        "",
        "IMPORTANT:",
        "- Raw files are only read; they are not cleaned or modified.",
        "- Timestamp values are not parsed or assigned a timezone.",
        "- No data values or analysis results have been invented.",
        "",
        "RAW DATA INSPECTION:",
    ]

    raw_files = find_raw_files()
    if not raw_files:
        report.append("  No CSV or JSON files were found in data/raw.")
    else:
        for file_path in raw_files:
            try:
                if file_path.suffix.lower() == ".csv":
                    dataframe = read_csv_file(file_path)
                else:
                    dataframe = read_json_file(file_path)
                report.extend(inspect_dataframe(file_path, dataframe))
            except (pd.errors.ParserError, OSError, ValueError) as error:
                relative_path = file_path.relative_to(PROJECT_ROOT)
                report.append(f"FILE: {relative_path.as_posix()}")
                report.append(f"  ERROR: Could not read this file: {error}")
            report.append("")

    report.extend(["", "DATASET DEFINITIONS:", ""])
    report.extend(describe_definition_file("README.md"))
    report.append("")
    report.extend(describe_definition_file("questions.md"))

    return "\n".join(report)


def main() -> int:
    """Run the inspection and save the report."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    report = build_report()

    print(report)

    try:
        REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_PATH.write_text(report + "\n", encoding="utf-8")
    except OSError as error:
        print(f"ERROR: Could not save report: {error}", file=sys.stderr)
        return 1

    print(f"\nInspection report saved to: {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
