"""Timestamp normalization helpers for the Zippto raw order data."""

from pathlib import Path
import re

import pandas as pd


IST_TIMEZONE = "Asia/Kolkata"
TIMEZONE_SUFFIX = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")


def normalize_created_at(
    dataframe: pd.DataFrame,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Return created_at_ist, timestamp_valid, and timestamp_error."""
    created_at = dataframe["created_at"].astype("string")
    source_system = dataframe["source_system"].astype("string")
    index = dataframe.index

    created_at_ist = pd.Series(
        pd.NaT,
        index=index,
        dtype="datetime64[ns, Asia/Kolkata]",
    )
    timestamp_valid = pd.Series(False, index=index, dtype="bool")
    timestamp_error = pd.Series("", index=index, dtype="string")

    legacy_mask = source_system.eq("legacy_pos")
    app_mask = source_system.eq("app")
    legacy_z_mask = created_at.str.endswith("Z", na=False)
    app_timezone_mask = created_at.str.contains(
        TIMEZONE_SUFFIX,
        regex=True,
        na=False,
    )

    valid_legacy = legacy_mask & legacy_z_mask
    valid_app = app_mask & ~app_timezone_mask

    # legacy_pos values are UTC timestamps ending in Z.
    if valid_legacy.any():
        parsed_legacy = pd.to_datetime(
            created_at.loc[valid_legacy],
            format="mixed",
            errors="coerce",
            utc=True,
        ).dt.tz_convert(IST_TIMEZONE)
        created_at_ist.loc[valid_legacy] = parsed_legacy

    # app values are already IST wall-clock times with no timezone suffix.
    if valid_app.any():
        parsed_app = pd.to_datetime(
            created_at.loc[valid_app],
            format="mixed",
            errors="coerce",
        )
        parsed_app = parsed_app.dt.tz_localize(IST_TIMEZONE)
        created_at_ist.loc[valid_app] = parsed_app

    parse_success = created_at_ist.notna()
    timestamp_valid.loc[parse_success] = True

    unsupported = ~(legacy_mask | app_mask)
    timestamp_error.loc[unsupported] = "Unsupported source_system"

    legacy_missing_z = legacy_mask & ~legacy_z_mask
    timestamp_error.loc[legacy_missing_z] = (
        "legacy_pos timestamp does not end in Z"
    )

    app_with_timezone = app_mask & app_timezone_mask
    timestamp_error.loc[app_with_timezone] = (
        "app timestamp includes timezone information"
    )

    parse_failure = (valid_legacy | valid_app) & ~parse_success
    timestamp_error.loc[parse_failure] = "Timestamp could not be parsed"

    return created_at_ist, timestamp_valid, timestamp_error


def validate_timestamp_conversion(
    dataframe: pd.DataFrame,
) -> tuple[int, int, pd.DataFrame]:
    """Validate source-specific conversion and return sample records."""
    valid = dataframe["timestamp_valid"].fillna(False)
    legacy_valid = valid & dataframe["source_system"].eq("legacy_pos")
    app_valid = valid & dataframe["source_system"].eq("app")

    # Re-parse each source according to the documented rule.
    legacy_expected = pd.Series(
        pd.NaT,
        index=dataframe.index,
        dtype="datetime64[ns, Asia/Kolkata]",
    )
    if legacy_valid.any():
        legacy_expected.loc[legacy_valid] = pd.to_datetime(
            dataframe.loc[legacy_valid, "created_at"],
            format="mixed",
            errors="coerce",
            utc=True,
        ).dt.tz_convert(IST_TIMEZONE)

    app_expected = pd.Series(
        pd.NaT,
        index=dataframe.index,
        dtype="datetime64[ns, Asia/Kolkata]",
    )
    if app_valid.any():
        app_expected.loc[app_valid] = pd.to_datetime(
            dataframe.loc[app_valid, "created_at"],
            format="mixed",
            errors="coerce",
        ).dt.tz_localize(IST_TIMEZONE)

    conversion_matches = pd.Series(False, index=dataframe.index)
    conversion_matches.loc[legacy_valid] = (
        dataframe.loc[legacy_valid, "created_at_ist"]
        == legacy_expected.loc[legacy_valid]
    )
    conversion_matches.loc[app_valid] = (
        dataframe.loc[app_valid, "created_at_ist"]
        == app_expected.loc[app_valid]
    )

    validated_count = int(conversion_matches.sum())
    invalid_count = int(valid.sum() - conversion_matches.sum())

    sample_columns = [
        "order_id",
        "source_system",
        "created_at",
        "created_at_ist",
        "timestamp_valid",
    ]
    samples = pd.concat(
        [
            dataframe.loc[legacy_valid, sample_columns].head(3),
            dataframe.loc[app_valid, sample_columns].head(3),
        ]
    )

    return validated_count, invalid_count, samples
