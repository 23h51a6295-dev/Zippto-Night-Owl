"""Clean and prepare raw Zippto order data without calculating KPIs."""

from pathlib import Path
import hashlib
import json
import sys

import pandas as pd

from data_quality_checks import build_quality_summary, normalize_city_series
from timezone_utils import normalize_created_at, validate_timestamp_conversion


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_PATH = PROJECT_ROOT / "reports" / "data_quality_audit.txt"


class DuplicateConflictError(ValueError):
    """Raised when repeated order IDs do not represent the same logical order."""


def hash_raw_files() -> dict[str, str]:
    """Hash every file in data/raw before and after processing."""
    hashes: dict[str, str] = {}
    for file_path in sorted(RAW_DATA_DIR.rglob("*")):
        if file_path.is_file():
            hashes[file_path.name] = hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest()
    return hashes


def load_raw_data() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict,
]:
    """Load required raw files and validate their basic schemas."""
    required_files = [
        "orders.csv",
        "customers.csv",
        "stores.csv",
        "riders.csv",
        "cost_rider_by_hour.csv",
        "cost_sheet.json",
    ]
    missing_files = [
        name for name in required_files if not (RAW_DATA_DIR / name).exists()
    ]
    if missing_files:
        raise FileNotFoundError(
            "Missing required raw files: " + ", ".join(missing_files)
        )

    orders = pd.read_csv(
        RAW_DATA_DIR / "orders.csv",
        dtype={
            "order_id": "string",
            "customer_id": "string",
            "store_id": "string",
            "rider_id": "string",
            "city": "string",
            "created_at": "string",
            "source_system": "string",
            "status": "string",
            "promo_code": "string",
        },
        low_memory=False,
    )
    customers = pd.read_csv(RAW_DATA_DIR / "customers.csv", dtype="string")
    stores = pd.read_csv(RAW_DATA_DIR / "stores.csv", dtype="string")
    riders = pd.read_csv(RAW_DATA_DIR / "riders.csv", dtype="string")
    rider_cost_mapping = pd.read_csv(
        RAW_DATA_DIR / "cost_rider_by_hour.csv"
    )

    with (RAW_DATA_DIR / "cost_sheet.json").open(
        "r",
        encoding="utf-8-sig",
    ) as file:
        cost_sheet = json.load(file)

    required_order_columns = {
        "order_id",
        "customer_id",
        "store_id",
        "rider_id",
        "city",
        "created_at",
        "source_system",
        "status",
        "gmv",
        "discount",
        "delivery_fee",
        "promo_code",
        "promised_minutes",
        "delivered_minutes",
        "is_test",
    }
    missing_order_columns = required_order_columns - set(orders.columns)
    if missing_order_columns:
        raise KeyError(
            "orders.csv missing columns: "
            + ", ".join(sorted(missing_order_columns))
        )

    required_cost_keys = {
        "gross_margin_on_goods",
        "packaging_cost_per_order",
        "night_store_cost_per_store_per_night_inr",
        "notes",
    }
    missing_cost_keys = required_cost_keys - set(cost_sheet)
    if missing_cost_keys:
        raise KeyError(
            "cost_sheet.json missing keys: "
            + ", ".join(sorted(missing_cost_keys))
        )

    return (
        orders,
        customers,
        stores,
        riders,
        rider_cost_mapping,
        cost_sheet,
    )


def normalize_orders(raw_orders: pd.DataFrame) -> pd.DataFrame:
    """Preserve raw fields and add timestamp/city normalization columns."""
    normalized = raw_orders.copy()
    (
        normalized["created_at_ist"],
        normalized["timestamp_valid"],
        normalized["timestamp_error"],
    ) = normalize_created_at(normalized)

    (
        normalized["normalized_city"],
        normalized["city_normalization_status"],
    ) = normalize_city_series(normalized["city"])

    return normalized


def _validate_repeated_order_ids(
    normalized_orders: pd.DataFrame,
    repeated_order_id_mask: pd.Series,
) -> tuple[dict[str, dict], list[str]]:
    """Validate normalized fields in every repeated order_id group."""
    logical_fields = [
        "customer_id",
        "store_id",
        "rider_id",
        "status",
        "gmv",
        "discount",
        "delivery_fee",
        "promo_code",
        "promised_minutes",
        "delivered_minutes",
        "is_test",
    ]
    validation: dict[str, dict] = {}
    conflicting_ids: list[str] = []

    repeated = normalized_orders.loc[repeated_order_id_mask]
    for order_id, group in repeated.groupby("order_id", sort=False):
        timestamp_conflict = (
            group["created_at_ist"].nunique(dropna=False) > 1
        )
        city_conflict = (
            group["normalized_city"].nunique(dropna=False) > 1
        )
        source_conflict = (
            group["source_system"].nunique(dropna=False) > 1
        )
        financial_conflict = (
            group[["gmv", "discount", "delivery_fee"]]
            .nunique(dropna=False)
            .gt(1)
            .any()
        )
        logical_conflict = any(
            group[field].nunique(dropna=False) > 1
            for field in logical_fields
        )
        conflict = (
            timestamp_conflict
            or city_conflict
            or logical_conflict
        )

        validation[str(order_id)] = {
            "timestamp_conflict": bool(timestamp_conflict),
            "city_conflict": bool(city_conflict),
            "source_system_conflict": bool(source_conflict),
            "financial_conflict": bool(financial_conflict),
            "logical_fields_conflict": bool(logical_conflict),
            "conflict": bool(conflict),
            "record_count": len(group),
            "canonical_row_index": int(group.index[0]),
        }
        if conflict:
            conflicting_ids.append(str(order_id))

    return validation, conflicting_ids


def canonicalize_orders(
    raw_orders: pd.DataFrame,
    normalized_orders: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Remove exact duplicates and validate repeated order IDs."""
    exact_duplicate_mask = raw_orders.duplicated(keep="first")
    repeated_order_id_mask = raw_orders["order_id"].duplicated(keep=False)

    validation, conflicting_ids = _validate_repeated_order_ids(
        normalized_orders,
        repeated_order_id_mask,
    )
    if conflicting_ids:
        raise DuplicateConflictError(
            "Repeated order IDs have conflicting normalized fields: "
            + ", ".join(conflicting_ids[:20])
        )

    without_exact = normalized_orders.loc[~exact_duplicate_mask].copy()
    canonical_orders = without_exact.drop_duplicates(
        subset=["order_id"],
        keep="first",
    )

    audit_rows: list[dict] = []
    repeated = normalized_orders.loc[repeated_order_id_mask]
    for order_id, group in repeated.groupby("order_id", sort=False):
        group_validation = validation[str(order_id)]
        raw_group = raw_orders.loc[group.index]
        exact_group = raw_group.duplicated(keep=False).all()

        for raw_index, row in group.iterrows():
            if exact_group:
                duplicate_type = "EXACT_DUPLICATE_GROUP"
            elif group_validation["source_system_conflict"]:
                duplicate_type = "CROSS_SYSTEM_DUPLICATE_EVENT"
            else:
                duplicate_type = "SAME_SYSTEM_DUPLICATE_EVENT"

            canonical_index = group_validation["canonical_row_index"]
            if raw_index == canonical_index:
                decision = "KEEP_CANONICAL"
            elif exact_duplicate_mask.loc[raw_index]:
                decision = "DROP_EXACT_DUPLICATE"
            else:
                decision = "DROP_DUPLICATE_AFTER_VALIDATION"

            audit_rows.append(
                {
                    "raw_row_index": int(raw_index),
                    "order_id": order_id,
                    "duplicate_type": duplicate_type,
                    "is_exact_duplicate_row": bool(
                        exact_duplicate_mask.loc[raw_index]
                    ),
                    "is_repeated_order_id": True,
                    "record_count_in_order_id": group_validation[
                        "record_count"
                    ],
                    "source_system": row["source_system"],
                    "source_system_conflict": group_validation[
                        "source_system_conflict"
                    ],
                    "created_at": row["created_at"],
                    "created_at_ist": row["created_at_ist"],
                    "timestamp_conflict": group_validation[
                        "timestamp_conflict"
                    ],
                    "city_original": row["city"],
                    "normalized_city": row["normalized_city"],
                    "city_conflict": group_validation["city_conflict"],
                    "status": row["status"],
                    "gmv": row["gmv"],
                    "discount": row["discount"],
                    "delivery_fee": row["delivery_fee"],
                    "financial_conflict": group_validation[
                        "financial_conflict"
                    ],
                    "logical_fields_conflict": group_validation[
                        "logical_fields_conflict"
                    ],
                    "validation_result": "VALIDATED_SAME_LOGICAL_ORDER",
                    "canonical_row_index": canonical_index,
                    "canonical_decision": decision,
                }
            )

    duplicate_audit = pd.DataFrame(audit_rows)
    if not duplicate_audit.empty:
        duplicate_audit = duplicate_audit.sort_values("raw_row_index")

    repeated_order_id_count = int(
        raw_orders.loc[repeated_order_id_mask, "order_id"].nunique()
    )
    repeated_order_id_rows = int(repeated_order_id_mask.sum())
    repeated_extra_count = int(
        without_exact["order_id"].duplicated(keep="first").sum()
    )

    summary = {
        "exact_duplicate_count": int(exact_duplicate_mask.sum()),
        "repeated_order_id_count": repeated_order_id_count,
        "repeated_order_id_rows": repeated_order_id_rows,
        "repeated_extra_count": repeated_extra_count,
        "canonical_records_retained": len(canonical_orders),
        "conflicting_order_id_count": len(conflicting_ids),
        "cross_system_duplicate_order_ids": int(
            sum(
                item["source_system_conflict"]
                for item in validation.values()
            )
        ),
        "same_system_duplicate_order_ids": int(
            sum(
                not item["source_system_conflict"]
                for item in validation.values()
            )
        ),
    }
    return canonical_orders, duplicate_audit, summary


def build_refund_data(
    canonical_orders: pd.DataFrame,
) -> tuple[pd.DataFrame, int, int]:
    """Create a separate refund table and link each refund to its order."""
    refunds = canonical_orders.loc[
        canonical_orders["status"].eq("REFUNDED")
    ].copy()
    suffix_mask = refunds["order_id"].str.endswith("-R", na=False)
    invalid_suffix_count = int((~suffix_mask).sum())

    refunds["original_order_id"] = refunds["order_id"].str[:-2]
    original_ids = canonical_orders.loc[
        ~canonical_orders["status"].eq("REFUNDED"),
        "order_id",
    ]
    refunds["matched_original_order"] = refunds[
        "original_order_id"
    ].isin(original_ids)
    refunds["refund_amount"] = -refunds["gmv"]

    unmatched_count = int((~refunds["matched_original_order"]).sum())
    return refunds, unmatched_count, invalid_suffix_count


def build_audit_report(
    raw_orders: pd.DataFrame,
    normalized_orders: pd.DataFrame,
    canonical_orders: pd.DataFrame,
    cleaned_orders: pd.DataFrame,
    cancelled_orders: pd.DataFrame,
    refunds: pd.DataFrame,
    duplicate_summary: dict,
    quality_summary: pd.DataFrame,
    validated_timestamp_count: int,
    invalid_timestamp_conversion_count: int,
    timestamp_samples: pd.DataFrame,
    unmatched_refund_count: int,
    invalid_refund_suffix_count: int,
    raw_integrity_pass: bool,
) -> str:
    """Build a beginner-friendly text report."""
    city_mapped = (
        normalized_orders["city_normalization_status"].eq("NORMALIZED").sum()
    )
    city_unknown = (
        normalized_orders["city_normalization_status"].eq("UNKNOWN").sum()
    )
    test_excluded = int(canonical_orders["is_test"].fillna(False).sum())

    lines = [
        "ZIP PTO NIGHT OWL - DATA QUALITY AUDIT",
        "Generated by src/02_clean_data.py",
        "",
        "IMPORTANT:",
        "- Raw files were read only; no raw file was modified.",
        "- Timestamp conversion happened before any night or launch classification.",
        "- No KPI or business result was calculated.",
        "",
        "PIPELINE COUNTS:",
        f"Original raw row count: {len(raw_orders)}",
        f"Exact duplicate rows after first occurrence: "
        f"{duplicate_summary['exact_duplicate_count']}",
        f"Repeated order IDs: "
        f"{duplicate_summary['repeated_order_id_count']}",
        f"Repeated order_id rows: "
        f"{duplicate_summary['repeated_order_id_rows']}",
        f"Canonical records retained: "
        f"{duplicate_summary['canonical_records_retained']}",
        f"Cross-system duplicate order IDs: "
        f"{duplicate_summary['cross_system_duplicate_order_ids']}",
        f"Same-system duplicate order IDs: "
        f"{duplicate_summary['same_system_duplicate_order_ids']}",
        f"Conflicting repeated order IDs: "
        f"{duplicate_summary['conflicting_order_id_count']}",
        f"Test orders excluded from cleaned_orders.csv: {test_excluded}",
        "",
        "STATUS COUNTS:",
        f"Raw DELIVERED: "
        f"{int(raw_orders['status'].eq('DELIVERED').sum())}",
        f"Cleaned DELIVERED (non-test): {len(cleaned_orders)}",
        f"Cancelled records saved separately: {len(cancelled_orders)}",
        f"Refund records saved separately: {len(refunds)}",
        "",
        "CITY NORMALIZATION:",
        f"Known city values mapped: {int(city_mapped)}",
        f"Unknown city values retained unchanged: {int(city_unknown)}",
        "",
        "TIMESTAMP NORMALIZATION:",
        f"UTC-to-IST conversion validated: {validated_timestamp_count}",
        f"Valid timestamps that failed re-validation: "
        f"{invalid_timestamp_conversion_count}",
        f"Invalid timestamps recorded: "
        f"{int((~normalized_orders['timestamp_valid']).sum())}",
        "",
        "TIMESTAMP VALIDATION SAMPLES:",
    ]

    if timestamp_samples.empty:
        lines.append("  (no valid samples)")
    else:
        lines.extend(
            "  " + line
            for line in timestamp_samples.to_string(index=False).splitlines()
        )

    lines.extend(
        [
            "",
            "REFUND LINKAGE:",
            f"Unmatched refunds: {unmatched_refund_count}",
            f"Refund rows with invalid -R suffix: "
            f"{invalid_refund_suffix_count}",
            "",
            "RAW FILE INTEGRITY:",
            "PASS" if raw_integrity_pass else "FAIL",
            "",
            "DATA QUALITY SUMMARY:",
        ]
    )

    for _, row in quality_summary.iterrows():
        lines.append(
            f"{row['status']} | {row['check_name']} | "
            f"count={row['failure_count']} | {row['details']}"
        )

    lines.extend(["", "DATA QUALITY ERRORS AND WARNINGS:"])
    issues = quality_summary.loc[
        quality_summary["status"].isin(["ERROR", "WARNING"])
    ]
    if issues.empty:
        lines.append("  None")
    else:
        for _, row in issues.iterrows():
            lines.append(
                f"  {row['status']} - {row['check_name']}: "
                f"{row['failure_count']} - {row['details']}"
            )

    return "\n".join(lines)


def write_outputs(
    cleaned_orders: pd.DataFrame,
    refunds: pd.DataFrame,
    cancelled_orders: pd.DataFrame,
    duplicate_audit: pd.DataFrame,
    quality_summary: pd.DataFrame,
    report: str,
) -> None:
    """Write the requested processed files and audit report."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    cleaned_orders.to_csv(
        PROCESSED_DATA_DIR / "cleaned_orders.csv",
        index=False,
    )
    refunds.to_csv(
        PROCESSED_DATA_DIR / "refunds.csv",
        index=False,
    )
    cancelled_orders.to_csv(
        PROCESSED_DATA_DIR / "cancelled_orders.csv",
        index=False,
    )
    duplicate_audit.to_csv(
        PROCESSED_DATA_DIR / "duplicate_audit.csv",
        index=False,
    )
    quality_summary.to_csv(
        PROCESSED_DATA_DIR / "data_quality_summary.csv",
        index=False,
    )
    REPORT_PATH.write_text(report + "\n", encoding="utf-8")


def main() -> int:
    """Run the cleaning pipeline and print its validation report."""
    raw_hashes_before = hash_raw_files()

    try:
        (
            raw_orders,
            customers,
            stores,
            riders,
            rider_cost_mapping,
            _,
        ) = load_raw_data()
        normalized_orders = normalize_orders(raw_orders)
        (
            validated_timestamp_count,
            invalid_timestamp_conversion_count,
            timestamp_samples,
        ) = validate_timestamp_conversion(normalized_orders)

        canonical_orders, duplicate_audit, duplicate_summary = (
            canonicalize_orders(raw_orders, normalized_orders)
        )
        refunds, unmatched_refund_count, invalid_suffix_count = (
            build_refund_data(canonical_orders)
        )

        cleaned_orders = canonical_orders.loc[
            canonical_orders["status"].eq("DELIVERED")
            & ~canonical_orders["is_test"].fillna(False)
        ].copy()
        cancelled_orders = canonical_orders.loc[
            canonical_orders["status"].eq("CANCELLED")
        ].copy()
        test_orders_excluded = int(
            canonical_orders["is_test"].fillna(False).sum()
        )

        quality_summary = build_quality_summary(
            raw_orders=raw_orders,
            normalized_orders=normalized_orders,
            customers=customers,
            stores=stores,
            riders=riders,
            rider_cost_mapping=rider_cost_mapping,
            exact_duplicate_count=duplicate_summary[
                "exact_duplicate_count"
            ],
            repeated_order_id_count=duplicate_summary[
                "repeated_order_id_count"
            ],
            conflicting_order_id_count=duplicate_summary[
                "conflicting_order_id_count"
            ],
            unmatched_refund_count=unmatched_refund_count,
            invalid_refund_suffix_count=invalid_suffix_count,
            test_orders_excluded=test_orders_excluded,
        )

        raw_hashes_after = hash_raw_files()
        raw_integrity_pass = raw_hashes_before == raw_hashes_after
        if not raw_integrity_pass:
            raise OSError(
                "A raw file changed during the cleaning pipeline."
            )

        report = build_audit_report(
            raw_orders=raw_orders,
            normalized_orders=normalized_orders,
            canonical_orders=canonical_orders,
            cleaned_orders=cleaned_orders,
            cancelled_orders=cancelled_orders,
            refunds=refunds,
            duplicate_summary=duplicate_summary,
            quality_summary=quality_summary,
            validated_timestamp_count=validated_timestamp_count,
            invalid_timestamp_conversion_count=(
                invalid_timestamp_conversion_count
            ),
            timestamp_samples=timestamp_samples,
            unmatched_refund_count=unmatched_refund_count,
            invalid_refund_suffix_count=invalid_suffix_count,
            raw_integrity_pass=raw_integrity_pass,
        )
        write_outputs(
            cleaned_orders,
            refunds,
            cancelled_orders,
            duplicate_audit,
            quality_summary,
            report,
        )
        print(report)
        return 0

    except (
        DuplicateConflictError,
        FileNotFoundError,
        KeyError,
        OSError,
        pd.errors.ParserError,
        ValueError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
