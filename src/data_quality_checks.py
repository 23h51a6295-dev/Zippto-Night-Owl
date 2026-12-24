"""Reusable data-quality checks for the cleaning pipeline."""

from typing import Any

import pandas as pd


CITY_MAP = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}


def normalize_city_series(
    city_series: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Map known city spellings and retain unknown values unchanged."""
    original = city_series.astype("string").str.strip()
    lookup_key = original.str.casefold()
    normalized = lookup_key.map(CITY_MAP)
    status = pd.Series("NORMALIZED", index=city_series.index, dtype="string")

    unknown = normalized.isna()
    normalized.loc[unknown] = original.loc[unknown]
    status.loc[unknown] = "UNKNOWN"

    return normalized, status


def _append_check(
    rows: list[dict[str, Any]],
    check_name: str,
    severity: str,
    failure_count: int,
    details: str,
) -> None:
    """Add one check result with consistent status labels."""
    if failure_count == 0:
        status = "PASS"
    elif severity == "ERROR":
        status = "ERROR"
    else:
        status = "WARNING"

    rows.append(
        {
            "check_name": check_name,
            "severity": severity,
            "failure_count": int(failure_count),
            "status": status,
            "details": details,
        }
    )


def build_quality_summary(
    raw_orders: pd.DataFrame,
    normalized_orders: pd.DataFrame,
    customers: pd.DataFrame,
    stores: pd.DataFrame,
    riders: pd.DataFrame,
    rider_cost_mapping: pd.DataFrame,
    exact_duplicate_count: int,
    repeated_order_id_count: int,
    conflicting_order_id_count: int,
    unmatched_refund_count: int,
    invalid_refund_suffix_count: int,
    test_orders_excluded: int,
) -> pd.DataFrame:
    """Create a table of data-quality checks and their outcomes."""
    rows: list[dict[str, Any]] = []

    required_fields = [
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
        "promised_minutes",
        "is_test",
    ]
    missing_required = raw_orders[required_fields].isna().any(axis=1).sum()
    _append_check(
        rows,
        "missing_required_order_values",
        "ERROR",
        int(missing_required),
        "Missing values in required order fields.",
    )

    missing_promo = raw_orders["promo_code"].isna().sum()
    _append_check(
        rows,
        "missing_promo_code",
        "WARNING",
        int(missing_promo),
        "Missing promo_code is not automatically treated as an error.",
    )

    missing_delivered_minutes = raw_orders["delivered_minutes"].isna().sum()
    _append_check(
        rows,
        "missing_delivered_minutes_all_statuses",
        "WARNING",
        int(missing_delivered_minutes),
        "Missing delivered_minutes retained; no imputation performed.",
    )

    delivered_missing_minutes = (
        raw_orders["status"].eq("DELIVERED")
        & raw_orders["delivered_minutes"].isna()
    ).sum()
    _append_check(
        rows,
        "missing_delivered_minutes_delivered",
        "ERROR",
        int(delivered_missing_minutes),
        "Delivered rows must have a recorded delivery time.",
    )

    _append_check(
        rows,
        "exact_duplicate_rows",
        "WARNING",
        exact_duplicate_count,
        "Identical rows after the first occurrence.",
    )

    _append_check(
        rows,
        "repeated_order_ids",
        "WARNING",
        repeated_order_id_count,
        "Order IDs occurring more than once before canonicalization.",
    )

    _append_check(
        rows,
        "conflicting_repeated_order_ids",
        "ERROR",
        conflicting_order_id_count,
        "Repeated IDs with conflicting normalized logical fields.",
    )

    invalid_timestamps = (~normalized_orders["timestamp_valid"]).sum()
    _append_check(
        rows,
        "invalid_timestamps",
        "ERROR",
        int(invalid_timestamps),
        "Timestamp rule violations or parsing failures.",
    )

    non_test = ~normalized_orders["is_test"].fillna(False)
    customer_refs = normalized_orders.loc[
        non_test,
        "customer_id",
    ].isin(customers["customer_id"])
    missing_customer_refs = (~customer_refs).sum()
    _append_check(
        rows,
        "customer_id_references_non_test",
        "ERROR",
        int(missing_customer_refs),
        "Non-test orders with customer IDs absent from customers.csv.",
    )

    test_missing_customer_refs = (
        normalized_orders["is_test"].fillna(False)
        & ~normalized_orders["customer_id"].isin(customers["customer_id"])
    ).sum()
    _append_check(
        rows,
        "test_only_customer_id_references",
        "WARNING",
        int(test_missing_customer_refs),
        "Test order customer IDs absent from the dimension; test rows are excluded.",
    )

    store_refs = normalized_orders.loc[
        non_test,
        "store_id",
    ].isin(stores["store_id"])
    _append_check(
        rows,
        "store_id_references_non_test",
        "ERROR",
        int((~store_refs).sum()),
        "Non-test orders with store IDs absent from stores.csv.",
    )

    rider_refs = normalized_orders.loc[
        non_test,
        "rider_id",
    ].isin(riders["rider_id"])
    _append_check(
        rows,
        "rider_id_references_non_test",
        "ERROR",
        int((~rider_refs).sum()),
        "Non-test orders with rider IDs absent from riders.csv.",
    )

    normalized_orders["normalized_city"] = normalized_orders[
        "normalized_city"
    ].astype("string")
    for dimension_name, id_column, dimension_df in [
        ("customer", "customer_id", customers),
        ("store", "store_id", stores),
        ("rider", "rider_id", riders),
    ]:
        dimension_city = dimension_df["city"].astype("string")
        dimension_normalized, _ = normalize_city_series(dimension_city)
        dimension_lookup = pd.DataFrame(
            {
                id_column: dimension_df[id_column],
                "dimension_city": dimension_normalized,
            }
        )
        joined = normalized_orders.loc[
            non_test,
            ["normalized_city", id_column],
        ].merge(dimension_lookup, on=id_column, how="left")
        mismatch = (
            joined["normalized_city"].notna()
            & joined["dimension_city"].notna()
            & joined["normalized_city"].ne(joined["dimension_city"])
        ).sum()
        _append_check(
            rows,
            f"{dimension_name}_city_consistency",
            "ERROR",
            int(mismatch),
            f"Order city differs from {dimension_name} dimension city.",
        )

    unknown_cities = normalized_orders["city_normalization_status"].eq(
        "UNKNOWN"
    ).sum()
    _append_check(
        rows,
        "unknown_city_values",
        "WARNING",
        int(unknown_cities),
        "City values outside the documented normalization mapping.",
    )

    gmv = normalized_orders["gmv"]
    discount = normalized_orders["discount"]
    delivery_fee = normalized_orders["delivery_fee"]
    status = normalized_orders["status"]
    invalid_financial = (
        gmv.isna()
        | discount.isna()
        | delivery_fee.isna()
        | discount.lt(0)
        | delivery_fee.lt(0)
        | (status.isin(["DELIVERED", "CANCELLED"]) & gmv.lt(0))
        | (status.eq("REFUNDED") & gmv.ge(0))
    )
    _append_check(
        rows,
        "negative_or_invalid_financial_values",
        "ERROR",
        int(invalid_financial.sum()),
        "Invalid GMV, discount, or delivery-fee values.",
    )

    delivered_minutes = normalized_orders["delivered_minutes"]
    impossible_times = delivered_minutes.notna() & delivered_minutes.lt(0)
    _append_check(
        rows,
        "impossible_delivery_times",
        "ERROR",
        int(impossible_times.sum()),
        "Delivery time is negative.",
    )

    valid_timestamp = normalized_orders["timestamp_valid"].fillna(False)
    mapped_hours = set(rider_cost_mapping["hour"].astype(int))
    order_hours = normalized_orders["created_at_ist"].dt.hour
    missing_rider_mappings = (
        valid_timestamp & ~order_hours.isin(mapped_hours)
    ).sum()
    _append_check(
        rows,
        "missing_rider_cost_mappings",
        "ERROR",
        int(missing_rider_mappings),
        "Valid timestamps have no rider cost mapping for their IST hour.",
    )

    for dimension_name, dimension_df, id_column in [
        ("customers", customers, "customer_id"),
        ("stores", stores, "store_id"),
        ("riders", riders, "rider_id"),
    ]:
        duplicate_ids = dimension_df[id_column].duplicated(keep="first").sum()
        exact_duplicates = dimension_df.duplicated(keep="first").sum()
        _append_check(
            rows,
            f"duplicate_{dimension_name}_records",
            "ERROR",
            int(duplicate_ids + exact_duplicates),
            "Duplicate dimension IDs or identical dimension rows.",
        )

    _append_check(
        rows,
        "unmatched_refunds",
        "ERROR",
        unmatched_refund_count,
        "Refund IDs without a matching original order ID.",
    )

    _append_check(
        rows,
        "refund_order_id_suffix",
        "ERROR",
        invalid_refund_suffix_count,
        "REFUNDED rows whose order ID does not end in -R.",
    )

    rows.append(
        {
            "check_name": "test_orders_excluded",
            "severity": "INFO",
            "failure_count": int(test_orders_excluded),
            "status": "INFO",
            "details": "Test rows excluded from cleaned_orders.csv.",
        }
    )

    return pd.DataFrame(rows)
