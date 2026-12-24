"""Calculate Zippto Night Owl business KPIs without changing raw or Phase 2 files."""

from pathlib import Path
from typing import Any
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
AGGREGATED_DATA_DIR = PROJECT_ROOT / "data" / "aggregated"
REPORT_PATH = PROJECT_ROOT / "reports" / "business_analysis_report.txt"
ANSWER_TABLE_PATH = PROJECT_ROOT / "reports" / "answer_table.csv"

IST_TIMEZONE = "Asia/Kolkata"
LAUNCH_AT = pd.Timestamp("2026-09-28 00:00:00", tz=IST_TIMEZONE)


def hash_raw_files() -> dict[str, str]:
    """Hash raw files before and after analysis."""
    hashes: dict[str, str] = {}
    for file_path in sorted(RAW_DATA_DIR.rglob("*")):
        if file_path.is_file():
            hashes[file_path.name] = hashlib.sha256(
                file_path.read_bytes()
            ).hexdigest()
    return hashes


def safe_divide(numerator: float, denominator: float) -> float:
    """Divide safely and return 0 when the denominator is zero."""
    if denominator == 0:
        return 0.0
    return float(numerator / denominator)


def load_inputs() -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
]:
    """Load processed, dimension, cost, assignment, and raw files."""
    required = [
        PROCESSED_DATA_DIR / "cleaned_orders.csv",
        PROCESSED_DATA_DIR / "refunds.csv",
        RAW_DATA_DIR / "stores.csv",
        RAW_DATA_DIR / "customers.csv",
        RAW_DATA_DIR / "experiment_assignment.csv",
        RAW_DATA_DIR / "cost_rider_by_hour.csv",
        RAW_DATA_DIR / "orders.csv",
        RAW_DATA_DIR / "cost_sheet.json",
    ]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required files: " + ", ".join(missing)
        )

    cleaned = pd.read_csv(
        PROCESSED_DATA_DIR / "cleaned_orders.csv",
        dtype={
            "order_id": "string",
            "customer_id": "string",
            "store_id": "string",
            "rider_id": "string",
            "normalized_city": "string",
            "created_at_ist": "string",
            "status": "string",
        },
        low_memory=False,
    )
    refunds = pd.read_csv(
        PROCESSED_DATA_DIR / "refunds.csv",
        dtype={
            "order_id": "string",
            "original_order_id": "string",
            "status": "string",
            "normalized_city": "string",
            "created_at_ist": "string",
        },
        low_memory=False,
    )
    stores = pd.read_csv(
        RAW_DATA_DIR / "stores.csv",
        dtype={"store_id": "string", "city": "string"},
        low_memory=False,
    )
    customers = pd.read_csv(
        RAW_DATA_DIR / "customers.csv",
        dtype={"customer_id": "string", "city": "string"},
        low_memory=False,
    )
    assignments = pd.read_csv(
        RAW_DATA_DIR / "experiment_assignment.csv",
        dtype={"customer_id": "string", "experiment_group": "string"},
        low_memory=False,
    )
    rider_costs = pd.read_csv(
        RAW_DATA_DIR / "cost_rider_by_hour.csv"
    )
    raw_orders = pd.read_csv(
        RAW_DATA_DIR / "orders.csv",
        dtype={
            "order_id": "string",
            "created_at": "string",
            "source_system": "string",
        },
        low_memory=False,
    )
    with (RAW_DATA_DIR / "cost_sheet.json").open(
        "r",
        encoding="utf-8-sig",
    ) as file:
        cost_sheet = json.load(file)

    required_cost_keys = {
        "gross_margin_on_goods",
        "packaging_cost_per_order",
        "night_store_cost_per_store_per_night_inr",
    }
    missing_cost_keys = required_cost_keys - set(cost_sheet)
    if missing_cost_keys:
        raise KeyError(
            "cost_sheet.json missing keys: "
            + ", ".join(sorted(missing_cost_keys))
        )

    return (
        cleaned,
        refunds,
        stores,
        customers,
        assignments,
        rider_costs,
        raw_orders,
        cost_sheet,
    )


def parse_ist(series: pd.Series) -> pd.Series:
    """Parse timezone-aware strings and convert to Asia/Kolkata."""
    parsed = pd.to_datetime(series, format="mixed", errors="coerce", utc=True)
    return parsed.dt.tz_convert(IST_TIMEZONE)


def validate_inputs(
    cleaned: pd.DataFrame,
    refunds: pd.DataFrame,
    stores: pd.DataFrame,
    assignments: pd.DataFrame,
    rider_costs: pd.DataFrame,
) -> None:
    """Stop if the Phase 2 outputs do not meet required business assumptions."""
    if not cleaned["status"].eq("DELIVERED").all():
        raise ValueError("cleaned_orders.csv contains non-DELIVERED records.")
    if cleaned["is_test"].fillna(False).any():
        raise ValueError("cleaned_orders.csv contains test orders.")
    if not cleaned["order_id"].is_unique:
        raise ValueError("cleaned_orders.csv has duplicate order_id values.")
    if cleaned.duplicated().any():
        raise ValueError("cleaned_orders.csv has exact duplicate rows.")
    if not refunds["status"].eq("REFUNDED").all():
        raise ValueError("refunds.csv contains non-REFUNDED records.")
    if not refunds["order_id"].str.endswith("-R", na=False).all():
        raise ValueError("refunds.csv contains invalid -R order IDs.")
    if not stores["night_enabled"].dtype == bool:
        stores["night_enabled"] = stores["night_enabled"].astype(bool)
    if not assignments["customer_id"].is_unique:
        raise ValueError("experiment_assignment.csv has duplicate customer IDs.")
    if not set(assignments["experiment_group"]).issubset(
        {"control", "free_delivery"}
    ):
        raise ValueError("experiment_assignment.csv has unknown groups.")
    if rider_costs["hour"].duplicated().any():
        raise ValueError("cost_rider_by_hour.csv has duplicate hours.")
    if set(rider_costs["hour"]) != set(range(24)):
        raise ValueError("cost_rider_by_hour.csv does not contain all 24 hours.")


def classify_delivered_orders(
    cleaned: pd.DataFrame,
    gross_margin_on_goods: float,
) -> pd.DataFrame:
    """Add IST date, launch-period, and night/day classifications."""
    orders = cleaned.copy()
    orders["created_at_ist_parsed"] = parse_ist(orders["created_at_ist"])
    if orders["created_at_ist_parsed"].isna().any():
        raise ValueError("cleaned_orders.csv contains invalid created_at_ist.")

    orders["ist_date"] = orders["created_at_ist_parsed"].dt.date
    orders["ist_hour"] = orders["created_at_ist_parsed"].dt.hour
    orders["is_night"] = orders["ist_hour"].lt(4)
    orders["is_since_launch"] = orders["created_at_ist_parsed"].ge(
        LAUNCH_AT
    )
    orders["net_revenue"] = (
        gross_margin_on_goods * (orders["gmv"] - orders["discount"])
        + orders["delivery_fee"]
    )
    return orders


def build_refund_links(
    refunds: pd.DataFrame,
    cleaned: pd.DataFrame,
) -> tuple[pd.DataFrame, int]:
    """Link refunds to original delivered orders and preserve original context."""
    original_context = cleaned[
        [
            "order_id",
            "normalized_city",
            "created_at_ist_parsed",
            "is_night",
            "is_since_launch",
        ]
    ].rename(
        columns={
            "order_id": "original_order_id",
            "normalized_city": "original_city",
            "created_at_ist_parsed": "original_created_at_ist",
            "is_night": "original_is_night",
            "is_since_launch": "original_is_since_launch",
        }
    )

    linked = refunds.merge(
        original_context,
        on="original_order_id",
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    unmatched = int((linked["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(
            f"{unmatched} refund rows do not link to a delivered original order."
        )

    linked["refund_amount"] = linked["gmv"].abs()
    linked["refund_gmv"] = linked["gmv"]
    linked["original_ist_date"] = linked[
        "original_created_at_ist"
    ].dt.date
    linked["original_ist_hour"] = linked[
        "original_created_at_ist"
    ].dt.hour
    return linked, unmatched


def build_store_night_grid(
    post_launch_orders: pd.DataFrame,
    stores: pd.DataFrame,
    night_store_cost: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build every enabled store × calendar-night since launch."""
    enabled_stores = stores.loc[
        stores["night_enabled"].astype(bool),
        ["store_id", "city"],
    ].copy()
    if enabled_stores.empty:
        raise ValueError("No night-enabled stores were found.")

    max_date = post_launch_orders["ist_date"].max()
    calendar_nights = pd.date_range(
        start=LAUNCH_AT.date(),
        end=max_date,
        freq="D",
    )
    grid = enabled_stores.merge(
        pd.DataFrame({"calendar_night": calendar_nights.date}),
        how="cross",
    )

    night_orders = post_launch_orders.loc[
        post_launch_orders["is_night"]
    ]
    order_counts = (
        night_orders.groupby(["store_id", "ist_date"])
        .size()
        .rename("night_order_count")
        .reset_index()
        .rename(columns={"ist_date": "calendar_night"})
    )
    grid = grid.merge(
        order_counts,
        on=["store_id", "calendar_night"],
        how="left",
    )
    grid["night_order_count"] = grid["night_order_count"].fillna(0).astype(int)
    grid["night_enabled"] = True
    grid["fixed_night_store_cost"] = night_store_cost

    enabled_ids = set(enabled_stores["store_id"])
    disabled_night_orders = post_launch_orders.loc[
        post_launch_orders["is_night"]
        & ~post_launch_orders["store_id"].isin(enabled_ids)
    ]

    grid_summary = {
        "expected_grid_rows": len(enabled_stores) * len(calendar_nights),
        "actual_grid_rows": len(grid),
        "calendar_night_count": len(calendar_nights),
        "night_enabled_store_count": len(enabled_stores),
        "zero_order_store_nights": int(
            grid["night_order_count"].eq(0).sum()
        ),
        "active_store_nights": int(
            grid["night_order_count"].gt(0).sum()
        ),
        "night_orders_from_disabled_stores": len(disabled_night_orders),
        "disabled_store_ids": sorted(
            disabled_night_orders["store_id"].dropna().unique().tolist()
        ),
        "fixed_night_store_cost_total": float(
            grid["fixed_night_store_cost"].sum()
        ),
    }
    return grid, grid_summary


def calculate_night_day_comparison(
    post_launch_orders: pd.DataFrame,
    grid_summary: dict[str, Any],
) -> pd.DataFrame:
    """Calculate night/day order, AOV, on-time, and contribution metrics."""
    rows: list[dict[str, Any]] = []
    night_store_cost = float(
        grid_summary["fixed_night_store_cost_total"]
    )

    for period, mask in [
        ("Night", post_launch_orders["is_night"]),
        ("Day", ~post_launch_orders["is_night"]),
    ]:
        period_orders = post_launch_orders.loc[mask]
        order_count = len(period_orders)
        delivered_gmv = float(period_orders["gmv"].sum())
        net_revenue = float(period_orders["net_revenue"].sum())
        rider_cost = float(period_orders["rider_cost"].sum())
        packaging_cost = float(
            period_orders["packaging_cost"].sum()
        )
        fixed_cost = night_store_cost if period == "Night" else 0.0
        total_cm = net_revenue - rider_cost - packaging_cost - fixed_cost
        on_time_count = int(
            period_orders["delivered_minutes"].le(
                period_orders["promised_minutes"]
            ).sum()
        )

        rows.append(
            {
                "period": period,
                "order_count": order_count,
                "delivered_gmv": delivered_gmv,
                "net_revenue": net_revenue,
                "rider_cost": rider_cost,
                "packaging_cost": packaging_cost,
                "night_store_cost": fixed_cost,
                "total_contribution_margin": total_cm,
                "contribution_margin_per_order": safe_divide(
                    total_cm,
                    order_count,
                ),
                "aov": safe_divide(delivered_gmv, order_count),
                "on_time_count": on_time_count,
                "on_time_percent": safe_divide(
                    on_time_count * 100.0,
                    order_count,
                ),
            }
        )

    return pd.DataFrame(rows)


def calculate_city_net_gmv(
    post_launch_orders: pd.DataFrame,
    linked_refunds: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate delivered GMV plus linked negative refund GMV by city."""
    delivered = (
        post_launch_orders.groupby("normalized_city")["gmv"]
        .sum()
        .rename("delivered_gmv")
    )
    refund_rows = linked_refunds.loc[
        linked_refunds["original_is_since_launch"]
    ]
    refunds = (
        refund_rows.groupby("original_city")["refund_gmv"]
        .sum()
        .rename("refund_gmv")
    )
    city_gmv = pd.concat([delivered, refunds], axis=1).fillna(0)
    city_gmv["net_gmv"] = (
        city_gmv["delivered_gmv"] + city_gmv["refund_gmv"]
    )
    city_gmv = city_gmv.rename_axis("city").reset_index()
    city_gmv["rank"] = city_gmv["net_gmv"].rank(
        method="min",
        ascending=False,
    ).astype(int)
    return city_gmv.sort_values(
        ["rank", "city"]
    ).reset_index(drop=True)


def calculate_city_profitability(
    post_launch_orders: pd.DataFrame,
    grid: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate city-level night and day contribution margins."""
    city_fixed_cost = (
        grid.groupby("city")["fixed_night_store_cost"]
        .sum()
        .rename("night_store_cost")
    )
    rows: list[dict[str, Any]] = []

    for city, city_orders in post_launch_orders.groupby(
        "normalized_city"
    ):
        night_orders = city_orders.loc[city_orders["is_night"]]
        day_orders = city_orders.loc[~city_orders["is_night"]]
        night_net = float(night_orders["net_revenue"].sum())
        night_rider = float(night_orders["rider_cost"].sum())
        night_pack = float(night_orders["packaging_cost"].sum())
        night_fixed = float(city_fixed_cost.get(city, 0.0))
        night_cm = night_net - night_rider - night_pack - night_fixed

        day_net = float(day_orders["net_revenue"].sum())
        day_rider = float(day_orders["rider_cost"].sum())
        day_pack = float(day_orders["packaging_cost"].sum())
        day_cm = day_net - day_rider - day_pack

        rows.append(
            {
                "city": city,
                "delivered_order_count": len(city_orders),
                "night_order_count": len(night_orders),
                "day_order_count": len(day_orders),
                "delivered_gmv": float(city_orders["gmv"].sum()),
                "night_net_revenue": night_net,
                "night_rider_cost": night_rider,
                "night_packaging_cost": night_pack,
                "night_store_cost": night_fixed,
                "night_total_contribution_margin": night_cm,
                "night_contribution_margin_per_order": safe_divide(
                    night_cm,
                    len(night_orders),
                ),
                "day_net_revenue": day_net,
                "day_rider_cost": day_rider,
                "day_packaging_cost": day_pack,
                "day_total_contribution_margin": day_cm,
                "day_contribution_margin_per_order": safe_divide(
                    day_cm,
                    len(day_orders),
                ),
                "total_contribution_margin": night_cm + day_cm,
            }
        )

    return pd.DataFrame(rows).sort_values(
        "night_contribution_margin_per_order"
    ).reset_index(drop=True)


def calculate_refund_analysis(
    post_launch_orders: pd.DataFrame,
    linked_refunds: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate refund rates for night and day original orders."""
    rows: list[dict[str, Any]] = []
    refund_rows = linked_refunds.loc[
        linked_refunds["original_is_since_launch"]
    ]

    for period, mask in [
        ("Night", post_launch_orders["is_night"]),
        ("Day", ~post_launch_orders["is_night"]),
    ]:
        delivered = post_launch_orders.loc[mask]
        refunds = refund_rows.loc[
            refund_rows["original_is_night"] == (period == "Night")
        ]
        delivered_gmv = float(delivered["gmv"].sum())
        refund_gmv = float(refunds["refund_gmv"].sum())
        absolute_refund_gmv = abs(refund_gmv)
        rows.append(
            {
                "period": period,
                "delivered_order_count": len(delivered),
                "delivered_gmv": delivered_gmv,
                "refund_count": len(refunds),
                "refund_gmv": refund_gmv,
                "absolute_refund_gmv": absolute_refund_gmv,
                "refund_rate_percent": safe_divide(
                    absolute_refund_gmv * 100.0,
                    delivered_gmv,
                ),
            }
        )

    return pd.DataFrame(rows)


def calculate_repeat_analysis(
    post_launch_orders: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Calculate user-level night repeat counts and repeat rate."""
    night_orders = post_launch_orders.loc[
        post_launch_orders["is_night"]
    ]
    counts = (
        night_orders.groupby("customer_id")
        .size()
        .rename("night_order_count")
        .reset_index()
    )
    counts["is_repeat_customer"] = counts["night_order_count"].ge(2)
    customers_with_night = len(counts)
    repeat_customers = int(counts["is_repeat_customer"].sum())
    summary = {
        "customers_with_at_least_one_night_order": customers_with_night,
        "customers_with_two_or_more_night_orders": repeat_customers,
        "night_repeat_rate_percent": safe_divide(
            repeat_customers * 100.0,
            customers_with_night,
        ),
    }
    return counts, summary


def calculate_experiment(
    post_launch_orders: pd.DataFrame,
    assignments: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Calculate user-level experiment averages and Welch's t-test."""
    night_counts = (
        post_launch_orders.loc[post_launch_orders["is_night"]]
        .groupby("customer_id")
        .size()
        .rename("night_order_count")
    )
    user_level = assignments.merge(
        night_counts,
        on="customer_id",
        how="left",
        validate="one_to_one",
    )
    user_level["night_order_count"] = (
        user_level["night_order_count"].fillna(0).astype(int)
    )

    group_stats = (
        user_level.groupby("experiment_group")["night_order_count"]
        .agg(["count", "sum", "mean", "std"])
        .reset_index()
    )
    stats = group_stats.set_index("experiment_group")
    treatment = user_level.loc[
        user_level["experiment_group"].eq("free_delivery"),
        "night_order_count",
    ]
    control = user_level.loc[
        user_level["experiment_group"].eq("control"),
        "night_order_count",
    ]
    test_result = ttest_ind(
        treatment,
        control,
        equal_var=False,
        nan_policy="raise",
    )

    treatment_mean = float(stats.loc["free_delivery", "mean"])
    control_mean = float(stats.loc["control", "mean"])
    lift = safe_divide(
        (treatment_mean / control_mean - 1.0) * 100.0,
        1.0,
    )
    result = pd.DataFrame(
        [
            {
                "experiment_group": "free_delivery",
                "assigned_user_count": int(
                    stats.loc["free_delivery", "count"]
                ),
                "night_order_count": int(
                    stats.loc["free_delivery", "sum"]
                ),
                "average_night_orders_per_user": treatment_mean,
            },
            {
                "experiment_group": "control",
                "assigned_user_count": int(
                    stats.loc["control", "count"]
                ),
                "night_order_count": int(
                    stats.loc["control", "sum"]
                ),
                "average_night_orders_per_user": control_mean,
            },
        ]
    )
    result["percentage_lift"] = lift
    result["welch_t_statistic"] = float(test_result.statistic)
    result["welch_p_value"] = float(test_result.pvalue)

    summary = {
        "assignment_row_count": len(assignments),
        "assignment_unique_customer_count": int(
            assignments["customer_id"].nunique()
        ),
        "treatment_user_count": int(
            stats.loc["free_delivery", "count"]
        ),
        "control_user_count": int(
            stats.loc["control", "count"]
        ),
        "treatment_average": treatment_mean,
        "control_average": control_mean,
        "percentage_lift": lift,
        "welch_t_statistic": float(test_result.statistic),
        "welch_p_value": float(test_result.pvalue),
    }
    return user_level, result, summary


def build_validation_results(
    cleaned: pd.DataFrame,
    refunds: pd.DataFrame,
    linked_refunds: pd.DataFrame,
    raw_orders: pd.DataFrame,
    post_launch_orders: pd.DataFrame,
    rider_costs: pd.DataFrame,
    grid: pd.DataFrame,
    grid_summary: dict[str, Any],
    experiment_summary: dict[str, Any],
    raw_integrity_pass: bool,
) -> pd.DataFrame:
    """Build validation results for Phase 3."""
    rows: list[dict[str, Any]] = []

    def add(
        check_name: str,
        status: str,
        failure_count: int,
        details: str,
    ) -> None:
        rows.append(
            {
                "check_name": check_name,
                "status": status,
                "failure_count": int(failure_count),
                "details": details,
            }
        )

    add(
        "raw_file_integrity",
        "PASS" if raw_integrity_pass else "FAIL",
        0 if raw_integrity_pass else 1,
        "Raw file hashes unchanged during analysis.",
    )
    add(
        "cleaned_status",
        "PASS" if cleaned["status"].eq("DELIVERED").all() else "FAIL",
        int((~cleaned["status"].eq("DELIVERED")).sum()),
        "All cleaned rows are DELIVERED.",
    )
    add(
        "test_orders",
        "PASS" if not cleaned["is_test"].fillna(False).any() else "FAIL",
        int(cleaned["is_test"].fillna(False).sum()),
        "No test orders remain.",
    )
    add(
        "unique_order_id",
        "PASS" if cleaned["order_id"].is_unique else "FAIL",
        int(cleaned["order_id"].duplicated().sum()),
        "Order IDs are unique.",
    )
    add(
        "refund_status_and_suffix",
        "PASS"
        if (
            refunds["status"].eq("REFUNDED").all()
            and refunds["order_id"].str.endswith("-R", na=False).all()
        )
        else "FAIL",
        int(
            (~refunds["status"].eq("REFUNDED")).sum()
            + (~refunds["order_id"].str.endswith("-R", na=False)).sum()
        ),
        "Refund status and -R suffix are valid.",
    )
    add(
        "refund_original_links",
        "PASS" if linked_refunds["_merge"].eq("both").all() else "FAIL",
        int((linked_refunds["_merge"] != "both").sum()),
        "Every refund links to a delivered original order.",
    )
    missing_rider_costs = int(
        post_launch_orders["rider_cost"].isna().sum()
    )
    add(
        "missing_rider_costs",
        "PASS" if missing_rider_costs == 0 else "FAIL",
        missing_rider_costs,
        "Every post-launch order has an hour mapping.",
    )
    grid_complete = (
        grid_summary["expected_grid_rows"]
        == grid_summary["actual_grid_rows"]
    )
    add(
        "store_night_grid_complete",
        "PASS" if grid_complete else "FAIL",
        0 if grid_complete else 1,
        "Grid contains every enabled store × calendar night.",
    )
    add(
        "zero_order_store_nights",
        "INFO"
        if grid_summary["zero_order_store_nights"] == 0
        else "WARNING",
        grid_summary["zero_order_store_nights"],
        "Zero-order store-nights are retained in the grid.",
    )
    night_count = int(post_launch_orders["is_night"].sum())
    day_count = int((~post_launch_orders["is_night"]).sum())
    reconcile = night_count + day_count == len(post_launch_orders)
    add(
        "night_day_reconciliation",
        "PASS" if reconcile else "FAIL",
        0 if reconcile else 1,
        "Night + day counts equal delivered post-launch rows.",
    )
    add(
        "night_orders_from_disabled_stores",
        "PASS"
        if grid_summary["night_orders_from_disabled_stores"] == 0
        else "WARNING",
        grid_summary["night_orders_from_disabled_stores"],
        "Night orders from stores not marked night_enabled.",
    )
    assignment_reconcile = (
        experiment_summary["assignment_row_count"]
        == experiment_summary["assignment_unique_customer_count"]
    )
    add(
        "experiment_assignment_reconciliation",
        "PASS" if assignment_reconcile else "FAIL",
        0 if assignment_reconcile else 1,
        "Assignment rows and unique assigned customers reconcile.",
    )
    utc_count = int(
        raw_orders["created_at"].str.endswith("Z", na=False).sum()
    )
    add(
        "utc_raw_rows",
        "INFO",
        utc_count,
        "UTC-stamped raw rows counted directly.",
    )
    add(
        "rider_cost_mapping_hours",
        "PASS"
        if set(rider_costs["hour"]) == set(range(24))
        else "FAIL",
        int(len(set(range(24)) - set(rider_costs["hour"]))),
        "All 24 rider-cost hours are present.",
    )
    add(
        "grid_fixed_cost_total",
        "INFO",
        int(grid["fixed_night_store_cost"].sum()),
        "Total fixed night-store cost from the complete grid.",
    )

    return pd.DataFrame(rows)


def build_answer_table(
    cleaned: pd.DataFrame,
    raw_orders: pd.DataFrame,
    duplicate_summary: dict[str, Any],
    utc_count: int,
    post_launch_orders: pd.DataFrame,
    city_gmv: pd.DataFrame,
    night_day: pd.DataFrame,
    city_profitability: pd.DataFrame,
    refund_analysis: pd.DataFrame,
    repeat_summary: dict[str, Any],
    experiment_summary: dict[str, Any],
) -> pd.DataFrame:
    """Create the 12-answer table with calculation descriptions."""
    night_row = night_day.loc[night_day["period"].eq("Night")].iloc[0]
    day_row = night_day.loc[night_day["period"].eq("Day")].iloc[0]
    night_share = safe_divide(
        int(post_launch_orders["is_night"].sum()) * 100.0,
        len(post_launch_orders),
    )
    city_gmv_text = "; ".join(
        f"{row['city']}: {row['net_gmv']:.2f}"
        for _, row in city_gmv.iterrows()
    )
    city_profit = city_profitability.iloc[0]
    refund_night = refund_analysis.loc[
        refund_analysis["period"].eq("Night")
    ].iloc[0]
    refund_day = refund_analysis.loc[
        refund_analysis["period"].eq("Day")
    ].iloc[0]

    rows = [
        {
            "question_number": 1,
            "question": "Total delivered orders after cleaning",
            "answer": str(len(cleaned)),
            "calculation_or_query": (
                "COUNT(*) from cleaned_orders.csv after Phase 2 filtering."
            ),
            "validation_note": "All rows are DELIVERED and non-test.",
        },
        {
            "question_number": 2,
            "question": "Net GMV by city since launch, ranked",
            "answer": city_gmv_text,
            "calculation_or_query": (
                "Delivered GMV grouped by normalized_city plus linked "
                "negative refund GMV attributed to the original order's city."
            ),
            "validation_note": "Ranks use descending net_gmv.",
        },
        {
            "question_number": 3,
            "question": "Night-order share since launch",
            "answer": f"{night_share:.4f}%",
            "calculation_or_query": (
                "Night post-launch order count / all post-launch delivered "
                "orders × 100."
            ),
            "validation_note": "Night is 00:00 inclusive to 04:00 exclusive.",
        },
        {
            "question_number": 4,
            "question": "Night and day AOV",
            "answer": (
                f"Night: {night_row['aov']:.2f}; "
                f"Day: {day_row['aov']:.2f}"
            ),
            "calculation_or_query": (
                "SUM(gmv) / delivered order count for night and day."
            ),
            "validation_note": "AOV uses GMV, not net GMV.",
        },
        {
            "question_number": 5,
            "question": "Night and day on-time percentage",
            "answer": (
                f"Night: {night_row['on_time_percent']:.4f}%; "
                f"Day: {day_row['on_time_percent']:.4f}%"
            ),
            "calculation_or_query": (
                "delivered_minutes <= promised_minutes, grouped by night/day."
            ),
            "validation_note": "No missing delivered_minutes imputation.",
        },
        {
            "question_number": 6,
            "question": "Night and day contribution margin per order",
            "answer": (
                f"Night: {night_row['contribution_margin_per_order']:.2f}; "
                f"Day: {day_row['contribution_margin_per_order']:.2f}"
            ),
            "calculation_or_query": (
                "Total CM / order count. Total CM = net revenue - rider cost "
                "- packaging - night store cost. Night fixed cost uses the "
                "complete enabled store × calendar-night grid."
            ),
            "validation_note": (
                f"Night total CM: {night_row['total_contribution_margin']:.2f}; "
                f"Day total CM: {day_row['total_contribution_margin']:.2f}"
            ),
        },
        {
            "question_number": 7,
            "question": "City with most negative night CM per order",
            "answer": (
                f"{city_profit['city']} "
                f"({city_profit['night_contribution_margin_per_order']:.2f})"
            ),
            "calculation_or_query": (
                "City night total CM / city night order count; fixed cost "
                "allocated to the city's enabled store-nights."
            ),
            "validation_note": "Lowest night CM per order.",
        },
        {
            "question_number": 8,
            "question": "Night repeat rate",
            "answer": (
                f"{repeat_summary['night_repeat_rate_percent']:.4f}%"
            ),
            "calculation_or_query": (
                "Customers with >=2 post-launch night orders / customers "
                "with >=1 post-launch night order × 100."
            ),
            "validation_note": (
                f"{repeat_summary['customers_with_two_or_more_night_orders']} "
                f"of {repeat_summary['customers_with_at_least_one_night_order']}."
            ),
        },
        {
            "question_number": 9,
            "question": "Night and day refund rates",
            "answer": (
                f"Night: {refund_night['refund_rate_percent']:.4f}%; "
                f"Day: {refund_day['refund_rate_percent']:.4f}%"
            ),
            "calculation_or_query": (
                "Absolute linked refund GMV / delivered GMV, grouped by "
                "the original order's night/day classification."
            ),
            "validation_note": "Refunds are attributed to original order context.",
        },
        {
            "question_number": 10,
            "question": "Duplicate order rows removed",
            "answer": (
                f"Exact duplicates: {duplicate_summary['exact_duplicate_count']}; "
                f"Repeated-ID extras after exact dedup: "
                f"{duplicate_summary['repeated_extra_after_exact']}; "
                f"Total: {duplicate_summary['total_removed']}"
            ),
            "calculation_or_query": (
                "Exact duplicate count from raw rows; repeated-ID extras "
                "counted after removing exact duplicates; totals do not overlap."
            ),
            "validation_note": (
                f"Repeated order IDs: "
                f"{duplicate_summary['repeated_order_id_count']}."
            ),
        },
        {
            "question_number": 11,
            "question": "Raw rows stamped in UTC",
            "answer": str(utc_count),
            "calculation_or_query": (
                "COUNT(*) from raw orders.csv where created_at ends with Z."
            ),
            "validation_note": "Counted directly; not hardcoded.",
        },
        {
            "question_number": 12,
            "question": "Experiment averages, lift, and Welch test",
            "answer": (
                f"Treatment: {experiment_summary['treatment_average']:.6f}; "
                f"Control: {experiment_summary['control_average']:.6f}; "
                f"Lift: {experiment_summary['percentage_lift']:.4f}%; "
                f"p-value: {experiment_summary['welch_p_value']:.12g}"
            ),
            "calculation_or_query": (
                "User-level night-order count for every assigned customer; "
                "Welch t-test on treatment/control user arrays."
            ),
            "validation_note": (
                f"Treatment users: "
                f"{experiment_summary['treatment_user_count']}; "
                f"Control users: "
                f"{experiment_summary['control_user_count']}."
            ),
        },
    ]
    return pd.DataFrame(rows)


def build_report(
    answer_table: pd.DataFrame,
    night_day: pd.DataFrame,
    city_gmv: pd.DataFrame,
    city_profitability: pd.DataFrame,
    refund_analysis: pd.DataFrame,
    repeat_summary: dict[str, Any],
    experiment_summary: dict[str, Any],
    grid_summary: dict[str, Any],
    validation: pd.DataFrame,
) -> str:
    """Build a beginner-friendly business-analysis report."""
    night = night_day.loc[night_day["period"].eq("Night")].iloc[0]
    day = night_day.loc[night_day["period"].eq("Day")].iloc[0]
    lines = [
        "ZIP PTO NIGHT OWL - BUSINESS ANALYSIS REPORT",
        "Generated by src/03_analyze_business.py",
        "",
        "EXECUTIVE SUMMARY",
        (
            f"Night orders generated a total contribution margin of "
            f"₹{night['total_contribution_margin']:,.2f}, or "
            f"₹{night['contribution_margin_per_order']:,.2f} per night order."
        ),
        (
            f"Day orders generated ₹{day['total_contribution_margin']:,.2f} "
            f"total, or ₹{day['contribution_margin_per_order']:,.2f} per "
            f"day order."
        ),
        (
            f"The experiment average was "
            f"{experiment_summary['treatment_average']:.6f} night orders "
            f"per treatment user versus "
            f"{experiment_summary['control_average']:.6f} per control user "
            f"(lift {experiment_summary['percentage_lift']:.4f}%, "
            f"Welch p-value {experiment_summary['welch_p_value']:.12g})."
        ),
        "",
        "ALL 12 ANSWERS",
    ]
    for _, row in answer_table.iterrows():
        lines.append(
            f"{int(row['question_number'])}. {row['question']}: "
            f"{row['answer']}"
        )
        lines.append(f"   Calculation: {row['calculation_or_query']}")

    lines.extend(["", "NIGHT VS DAY COMPARISON"])
    for _, row in night_day.iterrows():
        lines.append(
            f"{row['period']}: {int(row['order_count'])} orders; "
            f"AOV ₹{row['aov']:,.2f}; on-time "
            f"{row['on_time_percent']:.4f}%; total CM "
            f"₹{row['total_contribution_margin']:,.2f}; CM/order "
            f"₹{row['contribution_margin_per_order']:,.2f}."
        )

    lines.extend(["", "CITY-LEVEL PROFITABILITY"])
    for _, row in city_profitability.iterrows():
        lines.append(
            f"{row['city']}: night CM/order "
            f"₹{row['night_contribution_margin_per_order']:,.2f}; "
            f"night total CM ₹{row['night_total_contribution_margin']:,.2f}; "
            f"day CM/order ₹{row['day_contribution_margin_per_order']:,.2f}."
        )

    lines.extend(["", "CITY NET GMV RANKING"])
    for _, row in city_gmv.iterrows():
        lines.append(
            f"{int(row['rank'])}. {row['city']}: "
            f"₹{row['net_gmv']:,.2f}"
        )

    lines.extend(["", "REFUND ANALYSIS"])
    for _, row in refund_analysis.iterrows():
        lines.append(
            f"{row['period']}: refund rate "
            f"{row['refund_rate_percent']:.4f}%; absolute refund GMV "
            f"₹{row['absolute_refund_gmv']:,.2f}."
        )

    lines.extend(
        [
            "",
            "REPEAT-CUSTOMER ANALYSIS",
            (
                f"{repeat_summary['night_repeat_rate_percent']:.4f}% "
                f"({repeat_summary['customers_with_two_or_more_night_orders']} "
                f"of {repeat_summary['customers_with_at_least_one_night_order']} "
                f"customers)."
            ),
            "",
            "FREE-DELIVERY EXPERIMENT",
            (
                f"Treatment: {experiment_summary['treatment_user_count']} "
                f"users, {experiment_summary['treatment_average']:.6f} "
                f"night orders/user."
            ),
            (
                f"Control: {experiment_summary['control_user_count']} "
                f"users, {experiment_summary['control_average']:.6f} "
                f"night orders/user."
            ),
            (
                f"Lift: {experiment_summary['percentage_lift']:.4f}%; "
                f"Welch p-value: "
                f"{experiment_summary['welch_p_value']:.12g}."
            ),
            "",
            "FINANCIAL METHOD",
            "Net revenue = 22% × (GMV - discount) + delivery fee.",
            "Packaging cost = ₹7 per delivered order.",
            "Rider cost = rider_cost_per_order for the order's IST hour.",
            (
                "Night store cost = ₹2,300 per enabled store-night. "
                "The complete store × calendar-night grid includes zero-order "
                "store-nights."
            ),
            (
                "Night total CM = night net revenue - rider cost - packaging "
                "- complete-grid fixed cost. Night CM/order = total CM / "
                "night order count."
            ),
            "Day total CM excludes night store cost.",
            "",
            "DATA LIMITATIONS AND VALIDATION",
            (
                f"Complete grid: {grid_summary['actual_grid_rows']} rows "
                f"({grid_summary['night_enabled_store_count']} stores × "
                f"{grid_summary['calendar_night_count']} nights)."
            ),
            (
                f"Zero-order store-nights: "
                f"{grid_summary['zero_order_store_nights']}."
            ),
            (
                f"Night orders from stores not marked night_enabled: "
                f"{grid_summary['night_orders_from_disabled_stores']}."
            ),
            (
                "Refunds are attributed to the original order's date, city, "
                "and night/day group, not the refund row's own context."
            ),
            (
                "The experiment uses user-level arrays and includes every "
                "assigned customer, including zero-night users."
            ),
        ]
    )
    for _, row in validation.iterrows():
        lines.append(
            f"{row['status']} | {row['check_name']} | "
            f"count={row['failure_count']} | {row['details']}"
        )

    return "\n".join(lines)


def write_outputs(
    answer_table: pd.DataFrame,
    night_day: pd.DataFrame,
    city_gmv: pd.DataFrame,
    city_profitability: pd.DataFrame,
    refund_analysis: pd.DataFrame,
    repeat_counts: pd.DataFrame,
    experiment_user_level: pd.DataFrame,
    experiment_results: pd.DataFrame,
    grid: pd.DataFrame,
    validation: pd.DataFrame,
    report: str,
) -> None:
    """Write Phase 3 reports and detailed aggregated tables."""
    AGGREGATED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    ANSWER_TABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    answer_table.to_csv(ANSWER_TABLE_PATH, index=False)
    night_day.to_csv(
        AGGREGATED_DATA_DIR / "night_day_comparison.csv",
        index=False,
    )
    city_gmv.to_csv(
        AGGREGATED_DATA_DIR / "city_net_gmv.csv",
        index=False,
    )
    city_profitability.to_csv(
        AGGREGATED_DATA_DIR / "city_profitability.csv",
        index=False,
    )
    refund_analysis.to_csv(
        AGGREGATED_DATA_DIR / "refund_analysis.csv",
        index=False,
    )
    repeat_counts.to_csv(
        AGGREGATED_DATA_DIR / "night_repeat_user_level.csv",
        index=False,
    )
    experiment_user_level.to_csv(
        AGGREGATED_DATA_DIR / "experiment_user_level.csv",
        index=False,
    )
    experiment_results.to_csv(
        AGGREGATED_DATA_DIR / "experiment_results.csv",
        index=False,
    )
    grid.to_csv(
        AGGREGATED_DATA_DIR / "store_night_grid.csv",
        index=False,
    )
    validation.to_csv(
        AGGREGATED_DATA_DIR / "validation_results.csv",
        index=False,
    )
    REPORT_PATH.write_text(report + "\n", encoding="utf-8")


def main() -> int:
    """Run Phase 3 analysis and validation."""
    raw_hashes_before = hash_raw_files()

    try:
        (
            cleaned,
            refunds,
            stores,
            _,
            assignments,
            rider_costs,
            raw_orders,
            cost_sheet,
        ) = load_inputs()
        validate_inputs(
            cleaned,
            refunds,
            stores,
            assignments,
            rider_costs,
        )

        cleaned = classify_delivered_orders(
            cleaned,
            float(cost_sheet["gross_margin_on_goods"]),
        )
        linked_refunds, unmatched_refunds = build_refund_links(
            refunds,
            cleaned,
        )
        if unmatched_refunds:
            raise ValueError("Refund links failed.")

        post_launch_orders = cleaned.loc[
            cleaned["is_since_launch"]
        ].copy()
        post_launch_orders = post_launch_orders.merge(
            rider_costs,
            left_on="ist_hour",
            right_on="hour",
            how="left",
            validate="many_to_one",
        )
        post_launch_orders["rider_cost"] = post_launch_orders[
            "rider_cost_per_order"
        ]
        post_launch_orders["packaging_cost"] = float(
            cost_sheet["packaging_cost_per_order"]
        )
        if post_launch_orders["rider_cost"].isna().any():
            raise ValueError("A post-launch order has no rider cost mapping.")

        grid, grid_summary = build_store_night_grid(
            post_launch_orders,
            stores,
            float(
                cost_sheet[
                    "night_store_cost_per_store_per_night_inr"
                ]
            ),
        )
        night_day = calculate_night_day_comparison(
            post_launch_orders,
            grid_summary,
        )
        city_gmv = calculate_city_net_gmv(
            post_launch_orders,
            linked_refunds,
        )
        city_profitability = calculate_city_profitability(
            post_launch_orders,
            grid,
        )
        refund_analysis = calculate_refund_analysis(
            post_launch_orders,
            linked_refunds,
        )
        repeat_counts, repeat_summary = calculate_repeat_analysis(
            post_launch_orders,
        )
        experiment_user_level, experiment_results, experiment_summary = (
            calculate_experiment(post_launch_orders, assignments)
        )

        exact_duplicate_count = int(raw_orders.duplicated(keep="first").sum())
        exact_distinct = raw_orders.drop_duplicates()
        repeated_order_id_count = int(
            raw_orders["order_id"].duplicated(keep=False).sum()
        )
        repeated_unique_count = int(
            raw_orders.loc[
                raw_orders["order_id"].duplicated(keep=False),
                "order_id",
            ].nunique()
        )
        repeated_extra_after_exact = int(
            exact_distinct["order_id"].duplicated(keep="first").sum()
        )
        duplicate_summary = {
            "exact_duplicate_count": exact_duplicate_count,
            "repeated_order_id_rows": repeated_order_id_count,
            "repeated_order_id_count": repeated_unique_count,
            "repeated_extra_after_exact": repeated_extra_after_exact,
            "total_removed": (
                exact_duplicate_count + repeated_extra_after_exact
            ),
        }
        utc_count = int(
            raw_orders["created_at"].str.endswith("Z", na=False).sum()
        )

        raw_hashes_after = hash_raw_files()
        raw_integrity_pass = raw_hashes_before == raw_hashes_after
        if not raw_integrity_pass:
            raise OSError("A raw file changed during analysis.")

        validation = build_validation_results(
            cleaned=cleaned,
            refunds=refunds,
            linked_refunds=linked_refunds,
            raw_orders=raw_orders,
            post_launch_orders=post_launch_orders,
            rider_costs=rider_costs,
            grid=grid,
            grid_summary=grid_summary,
            experiment_summary=experiment_summary,
            raw_integrity_pass=raw_integrity_pass,
        )
        answer_table = build_answer_table(
            cleaned=cleaned,
            raw_orders=raw_orders,
            duplicate_summary=duplicate_summary,
            utc_count=utc_count,
            post_launch_orders=post_launch_orders,
            city_gmv=city_gmv,
            night_day=night_day,
            city_profitability=city_profitability,
            refund_analysis=refund_analysis,
            repeat_summary=repeat_summary,
            experiment_summary=experiment_summary,
        )
        report = build_report(
            answer_table=answer_table,
            night_day=night_day,
            city_gmv=city_gmv,
            city_profitability=city_profitability,
            refund_analysis=refund_analysis,
            repeat_summary=repeat_summary,
            experiment_summary=experiment_summary,
            grid_summary=grid_summary,
            validation=validation,
        )
        write_outputs(
            answer_table=answer_table,
            night_day=night_day,
            city_gmv=city_gmv,
            city_profitability=city_profitability,
            refund_analysis=refund_analysis,
            repeat_counts=repeat_counts,
            experiment_user_level=experiment_user_level,
            experiment_results=experiment_results,
            grid=grid,
            validation=validation,
            report=report,
        )
        print(report)
        return 0

    except (
        FileNotFoundError,
        KeyError,
        OSError,
        ValueError,
        pd.errors.ParserError,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
