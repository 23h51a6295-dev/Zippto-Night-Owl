"""Professional Streamlit dashboard for the Zippto Night Owl analysis."""

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
AGGREGATED_DIR = PROJECT_ROOT / "data" / "aggregated"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"

LAUNCH_AT = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")


@st.cache_data
def load_csv(path: Path, required_columns: list[str]) -> pd.DataFrame:
    """Read one CSV and stop with a clear message if it is unusable."""
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    dataframe = pd.read_csv(path, low_memory=False)
    missing_columns = [
        column for column in required_columns if column not in dataframe.columns
    ]
    if missing_columns:
        raise ValueError(
            f"{path.name} is missing required columns: "
            + ", ".join(missing_columns)
        )
    if dataframe.empty:
        raise ValueError(f"{path.name} contains no rows.")

    return dataframe


def load_dashboard_data() -> dict[str, pd.DataFrame]:
    """Load every dashboard source file."""
    required_columns = {
        "night_day_comparison.csv": [
            "period",
            "order_count",
            "delivered_gmv",
            "net_revenue",
            "rider_cost",
            "packaging_cost",
            "night_store_cost",
            "total_contribution_margin",
            "contribution_margin_per_order",
            "aov",
            "on_time_count",
            "on_time_percent",
        ],
        "city_profitability.csv": [
            "city",
            "delivered_order_count",
            "night_order_count",
            "day_order_count",
            "night_net_revenue",
            "night_rider_cost",
            "night_packaging_cost",
            "night_store_cost",
            "night_total_contribution_margin",
            "night_contribution_margin_per_order",
            "day_contribution_margin_per_order",
            "total_contribution_margin",
        ],
        "city_net_gmv.csv": [
            "city",
            "delivered_gmv",
            "refund_gmv",
            "net_gmv",
            "rank",
        ],
        "refund_analysis.csv": [
            "period",
            "delivered_order_count",
            "delivered_gmv",
            "refund_count",
            "refund_gmv",
            "absolute_refund_gmv",
            "refund_rate_percent",
        ],
        "night_repeat_user_level.csv": [
            "customer_id",
            "night_order_count",
            "is_repeat_customer",
        ],
        "experiment_results.csv": [
            "experiment_group",
            "assigned_user_count",
            "night_order_count",
            "average_night_orders_per_user",
            "percentage_lift",
            "welch_t_statistic",
            "welch_p_value",
        ],
        "experiment_user_level.csv": [
            "customer_id",
            "experiment_group",
            "assigned_at",
            "night_order_count",
        ],
        "store_night_grid.csv": [
            "store_id",
            "city",
            "calendar_night",
            "night_order_count",
            "night_enabled",
            "fixed_night_store_cost",
        ],
        "validation_results.csv": [
            "check_name",
            "status",
            "failure_count",
            "details",
        ],
        "cleaned_orders.csv": [
            "order_id",
            "customer_id",
            "store_id",
            "city",
            "created_at_ist",
            "status",
            "is_test",
            "normalized_city",
        ],
        "answer_table.csv": [
            "question_number",
            "question",
            "answer",
            "calculation_or_query",
            "validation_note",
        ],
    }

    paths = {
        "night_day": AGGREGATED_DIR / "night_day_comparison.csv",
        "city_profitability": AGGREGATED_DIR / "city_profitability.csv",
        "city_net_gmv": AGGREGATED_DIR / "city_net_gmv.csv",
        "refund_analysis": AGGREGATED_DIR / "refund_analysis.csv",
        "repeat_user_level": AGGREGATED_DIR / "night_repeat_user_level.csv",
        "experiment_results": AGGREGATED_DIR / "experiment_results.csv",
        "experiment_user_level": AGGREGATED_DIR / "experiment_user_level.csv",
        "store_night_grid": AGGREGATED_DIR / "store_night_grid.csv",
        "validation": AGGREGATED_DIR / "validation_results.csv",
        "cleaned_orders": PROCESSED_DIR / "cleaned_orders.csv",
        "answer_table": REPORTS_DIR / "answer_table.csv",
    }

    loaded: dict[str, pd.DataFrame] = {}
    for key, path in paths.items():
        loaded[key] = load_csv(path, required_columns[path.name])
    return loaded


def require_numeric(
    dataframe: pd.DataFrame,
    columns: list[str],
    source_name: str,
) -> pd.DataFrame:
    """Convert required columns to numbers and reject invalid values."""
    converted = dataframe.copy()
    for column in columns:
        converted[column] = pd.to_numeric(
            converted[column],
            errors="coerce",
        )
        invalid_count = int(converted[column].isna().sum())
        if invalid_count:
            raise ValueError(
                f"{source_name} has {invalid_count} invalid values in "
                f"'{column}'."
            )
    return converted


def prepare_data(data: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Validate and prepare the loaded data for dashboard calculations."""
    prepared = data.copy()

    numeric_columns = {
        "night_day": [
            "order_count",
            "delivered_gmv",
            "net_revenue",
            "rider_cost",
            "packaging_cost",
            "night_store_cost",
            "total_contribution_margin",
            "contribution_margin_per_order",
            "aov",
            "on_time_count",
            "on_time_percent",
        ],
        "city_profitability": [
            "delivered_order_count",
            "night_order_count",
            "day_order_count",
            "night_net_revenue",
            "night_rider_cost",
            "night_packaging_cost",
            "night_store_cost",
            "night_total_contribution_margin",
            "night_contribution_margin_per_order",
            "day_contribution_margin_per_order",
            "total_contribution_margin",
        ],
        "city_net_gmv": [
            "delivered_gmv",
            "refund_gmv",
            "net_gmv",
            "rank",
        ],
        "refund_analysis": [
            "delivered_order_count",
            "delivered_gmv",
            "refund_count",
            "refund_gmv",
            "absolute_refund_gmv",
            "refund_rate_percent",
        ],
        "repeat_user_level": ["night_order_count"],
        "experiment_results": [
            "assigned_user_count",
            "night_order_count",
            "average_night_orders_per_user",
            "percentage_lift",
            "welch_t_statistic",
            "welch_p_value",
        ],
        "experiment_user_level": ["night_order_count"],
        "store_night_grid": [
            "night_order_count",
            "fixed_night_store_cost",
        ],
        "validation": ["failure_count"],
    }

    for key, columns in numeric_columns.items():
        prepared[key] = require_numeric(
            prepared[key],
            columns,
            key,
        )

    repeat_flags = (
        prepared["repeat_user_level"]["is_repeat_customer"]
        .astype(str)
        .str.lower()
    )
    valid_repeat_flags = repeat_flags.isin(["true", "false"])
    if not valid_repeat_flags.all():
        invalid_count = int((~valid_repeat_flags).sum())
        raise ValueError(
            "night_repeat_user_level.csv has "
            f"{invalid_count} invalid repeat flags."
        )
    prepared["repeat_user_level"]["is_repeat_customer"] = (
        repeat_flags.eq("true")
    )

    cleaned = prepared["cleaned_orders"].copy()
    cleaned["created_at_ist_parsed"] = pd.to_datetime(
        cleaned["created_at_ist"],
        format="mixed",
        errors="coerce",
        utc=True,
    ).dt.tz_convert("Asia/Kolkata")
    invalid_timestamp_count = int(
        cleaned["created_at_ist_parsed"].isna().sum()
    )
    if invalid_timestamp_count:
        raise ValueError(
            f"cleaned_orders.csv has {invalid_timestamp_count} invalid "
            "created_at_ist values."
        )
    cleaned["ist_hour"] = cleaned["created_at_ist_parsed"].dt.hour
    cleaned["is_night"] = cleaned["ist_hour"].lt(4)
    cleaned["is_since_launch"] = cleaned[
        "created_at_ist_parsed"
    ].ge(LAUNCH_AT)
    prepared["cleaned_orders"] = cleaned

    if not prepared["night_day"]["period"].isin(["Night", "Day"]).all():
        raise ValueError(
            "night_day_comparison.csv contains an invalid period."
        )
    if not prepared["refund_analysis"]["period"].isin(
        ["Night", "Day"]
    ).all():
        raise ValueError(
            "refund_analysis.csv contains an invalid period."
        )

    return prepared


def format_indian_currency(value: float) -> str:
    """Format a number as Indian rupees for dashboard cards."""
    sign = "-" if value < 0 else ""
    amount = abs(float(value))
    whole, dot, decimal = f"{amount:.2f}".partition(".")
    last_three = whole[-3:]
    remaining = whole[:-3]
    groups = []
    while remaining:
        groups.append(remaining[-2:])
        remaining = remaining[:-2]
    formatted = ",".join(reversed(groups))
    if formatted:
        formatted += "," + last_three
    else:
        formatted = last_three
    return f"{sign}₹{formatted}.{decimal}"


def apply_plot_theme(
    fig: go.Figure,
    title: str,
    height: int = 390,
) -> go.Figure:
    """Apply a consistent business presentation theme."""
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=18, color="#0F172A"),
            x=0.02,
            xanchor="left",
        ),
        template="plotly_white",
        font=dict(family="Arial, sans-serif", size=13, color="#334155"),
        height=height,
        margin=dict(l=45, r=30, t=72, b=48),
        legend_title_text="",
        hovermode="x unified",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        hoverlabel=dict(
            bgcolor="#0F172A",
            font=dict(color="#FFFFFF", size=12),
        ),
    )
    fig.update_xaxes(
        title_font=dict(size=13, color="#475569"),
        tickfont=dict(size=12, color="#475569"),
        showgrid=False,
        zeroline=False,
        linecolor="#CBD5E1",
    )
    fig.update_yaxes(
        title_font=dict(size=13, color="#475569"),
        tickfont=dict(size=12, color="#475569"),
        gridcolor="#E2E8F0",
        zeroline=True,
        zerolinecolor="#94A3B8",
        zerolinewidth=1,
        linecolor="#CBD5E1",
    )
    return fig


def metric_row(
    values: list[tuple[str, str, str]],
    deltas: list[tuple[str, str] | None] | None = None,
) -> None:
    """Render one row of KPI cards."""
    columns = st.columns(len(values))
    for index, (column, (label, value, help_text)) in enumerate(
        zip(columns, values)
    ):
        metric_options: dict[str, Any] = {}
        if deltas and deltas[index]:
            metric_options["delta"] = deltas[index][0]
            metric_options["delta_color"] = deltas[index][1]
        column.metric(
            label=label,
            value=value,
            help=help_text,
            **metric_options,
        )


def section_header(title: str, subtitle: str) -> None:
    """Render a consistent section heading."""
    st.markdown(
        f"""
        <div class="section-header">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpis(data: dict[str, pd.DataFrame]) -> None:
    """Render the six required headline KPI cards."""
    night_day = data["night_day"]
    night = night_day.loc[night_day["period"].eq("Night")].iloc[0]
    day = night_day.loc[night_day["period"].eq("Day")].iloc[0]
    refund = data["refund_analysis"].loc[
        data["refund_analysis"]["period"].eq("Night")
    ].iloc[0]
    repeat = data["repeat_user_level"]
    repeat_rate = (
        repeat["is_repeat_customer"].mean() * 100.0
    )
    total_orders = night_day["order_count"].sum()
    night_share = night["order_count"] / total_orders * 100.0

    metric_row(
        [
            (
                "Night orders",
                f"{int(night['order_count']):,}",
                "Post-launch delivered, non-test night orders.",
            ),
            (
                "Night share",
                f"{night_share:.2f}%",
                "Night orders / all post-launch delivered orders.",
            ),
            (
                "Night CM / order",
                format_indian_currency(
                    night["contribution_margin_per_order"]
                ),
                "Night contribution margin divided by night order count.",
            ),
        ]
        ,
        deltas=[None, None, ("Negative", "normal")],
    )
    metric_row(
        [
            (
                "Day CM / order",
                format_indian_currency(
                    day["contribution_margin_per_order"]
                ),
                "Day contribution margin divided by day order count.",
            ),
            (
                "Night on-time",
                f"{night['on_time_percent']:.2f}%",
                "Delivered minutes <= promised minutes.",
            ),
            (
                "Night refund rate",
                f"{refund['refund_rate_percent']:.2f}%",
                "Absolute linked refund GMV / delivered GMV.",
            ),
        ]
        ,
        deltas=[("Positive", "normal"), None, None],
    )

    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-label">BUSINESS INSIGHT</div>
            <div>
                Night operations currently have a negative contribution
                margin per order
                ({format_indian_currency(night['contribution_margin_per_order'])}),
                while repeat-customer activity remains strong at
                {repeat_rate:.2f}%.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_night_day_comparison(
    data: dict[str, pd.DataFrame],
    period_filter: str,
) -> None:
    """Render four Night vs Day comparison charts."""
    comparison = data["night_day"].copy()
    if period_filter != "All":
        comparison = comparison.loc[
            comparison["period"].eq(period_filter)
        ]
    if comparison.empty:
        st.warning("No Night vs Day rows match the selected period.")
        return

    chart_specs = [
        ("order_count", "Order volume", "Orders", ",.0f"),
        ("aov", "Average order value", "₹", ",.2f"),
        ("on_time_percent", "On-time percentage", "%", ".2f"),
        (
            "contribution_margin_per_order",
            "Contribution margin per order",
            "₹",
            ",.2f",
        ),
    ]
    columns = st.columns(2)
    for index, (column_name, title, unit, number_format) in enumerate(
        chart_specs
    ):
        color_map = {
            "Night": "#3155D9",
            "Day": "#13A89E",
        }
        if column_name == "contribution_margin_per_order":
            color_map = {
                "Night": "#D9485F",
                "Day": "#159A72",
            }
        fig = px.bar(
            comparison,
            x="period",
            y=column_name,
            color="period",
            text_auto=".2f",
            color_discrete_map=color_map,
        )
        fig.update_traces(
            textfont=dict(size=12, color="#0F172A"),
            marker_line_width=0,
            hovertemplate=(
                "<b>%{x}</b><br>"
                f"{title}: %{{y:{number_format}}} {unit}"
                "<extra></extra>"
            ),
        )
        fig.update_yaxes(title_text=unit)
        fig.update_xaxes(
            title_text="",
            categoryorder="array",
            categoryarray=["Night", "Day"],
        )
        fig.update_layout(height=370, bargap=0.38)
        if column_name == "contribution_margin_per_order":
            fig.add_hline(
                y=0,
                line_dash="dash",
                line_color="#64748B",
                line_width=1,
            )
        apply_plot_theme(fig, title, height=370)
        columns[index % 2].plotly_chart(fig, use_container_width=True)


def render_city_charts(
    data: dict[str, pd.DataFrame],
    selected_cities: list[str],
) -> None:
    """Render city profitability and city net-GMV charts."""
    profitability = data["city_profitability"].copy()
    net_gmv = data["city_net_gmv"].copy()
    if selected_cities:
        profitability = profitability.loc[
            profitability["city"].isin(selected_cities)
        ]
        net_gmv = net_gmv.loc[net_gmv["city"].isin(selected_cities)]

    if profitability.empty or net_gmv.empty:
        st.warning("No city rows match the selected city filter.")
        return

    profitability = profitability.sort_values(
        "night_contribution_margin_per_order"
    )
    profitability["margin_status"] = profitability[
        "night_contribution_margin_per_order"
    ].apply(
        lambda value: "Negative" if value < 0 else "Positive"
    )
    fig_profit = px.bar(
        profitability,
        x="night_contribution_margin_per_order",
        y="city",
        orientation="h",
        color="margin_status",
        color_discrete_map={
            "Negative": "#D9485F",
            "Positive": "#159A72",
        },
        text_auto=".2f",
    )
    fig_profit.update_layout(
        showlegend=True,
        yaxis={"categoryorder": "array", "categoryarray": profitability["city"]},
        height=430,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
    )
    fig_profit.update_traces(
        hovertemplate="<b>%{y}</b><br>Night CM/order: ₹%{x:,.2f}<extra></extra>"
    )
    fig_profit.add_vline(
        x=0,
        line_dash="dash",
        line_color="#64748B",
        line_width=1,
    )
    fig_profit.update_xaxes(title_text="Night CM per order (₹)")
    fig_profit.update_yaxes(title_text="")
    apply_plot_theme(
        fig_profit,
        "City night profitability",
        height=430,
    )
    st.plotly_chart(fig_profit, use_container_width=True)

    net_gmv = net_gmv.sort_values("rank")
    fig_gmv = px.bar(
        net_gmv,
        x="net_gmv",
        y="city",
        orientation="h",
        text_auto=".2f",
        color_discrete_sequence=["#4F46E5"],
    )
    fig_gmv.update_layout(
        yaxis={"categoryorder": "array", "categoryarray": net_gmv["city"]},
        height=430,
    )
    fig_gmv.update_traces(
        hovertemplate="<b>%{y}</b><br>Net GMV: ₹%{x:,.2f}<extra></extra>"
    )
    fig_gmv.update_xaxes(title_text="Net GMV (₹)")
    fig_gmv.update_yaxes(title_text="")
    apply_plot_theme(
        fig_gmv,
        "City net GMV ranking",
        height=430,
    )
    st.plotly_chart(fig_gmv, use_container_width=True)


def render_hourly_chart(
    data: dict[str, pd.DataFrame],
    selected_cities: list[str],
) -> None:
    """Derive post-launch night order volume by IST hour."""
    cleaned = data["cleaned_orders"].copy()
    cleaned = cleaned.loc[
        cleaned["is_since_launch"]
        & cleaned["is_night"]
    ]
    if selected_cities:
        cleaned = cleaned.loc[
            cleaned["normalized_city"].isin(selected_cities)
        ]

    hourly = (
        cleaned.groupby("ist_hour")
        .size()
        .rename("order_count")
        .reset_index()
    )
    hourly = hourly.set_index("ist_hour").reindex(
        range(4),
        fill_value=0,
    ).reset_index()
    hourly["hour_label"] = hourly["ist_hour"].apply(
        lambda hour: f"{int(hour):02d}:00"
    )

    fig = px.bar(
        hourly,
        x="hour_label",
        y="order_count",
        text_auto=True,
        color_discrete_sequence=["#3155D9"],
    )
    fig.update_traces(
        textfont=dict(size=12, color="#0F172A"),
        hovertemplate="<b>%{x}</b><br>Night orders: %{y:,}<extra></extra>",
    )
    fig.update_xaxes(
        title_text="IST hour",
        categoryorder="array",
        categoryarray=hourly["hour_label"].tolist(),
    )
    fig.update_yaxes(title_text="Night orders")
    fig.update_layout(height=430, bargap=0.32)
    apply_plot_theme(fig, "Hourly night order volume", height=430)
    st.plotly_chart(fig, use_container_width=True)


def render_refund_chart(
    data: dict[str, pd.DataFrame],
    period_filter: str,
) -> None:
    """Render night/day refund-rate comparison."""
    refunds = data["refund_analysis"].copy()
    if period_filter != "All":
        refunds = refunds.loc[refunds["period"].eq(period_filter)]
    if refunds.empty:
        st.warning("No refund rows match the selected period.")
        return

    fig = px.bar(
        refunds,
        x="period",
        y="refund_rate_percent",
        color="period",
        text_auto=".2f",
        color_discrete_map={
            "Night": "#D9485F",
            "Day": "#13A89E",
        },
    )
    fig.update_traces(
        hovertemplate="<b>%{x}</b><br>Refund rate: %{y:.2f}%<extra></extra>"
    )
    fig.update_yaxes(title_text="Refund rate (%)")
    fig.update_xaxes(title_text="")
    fig.update_layout(height=390, bargap=0.38)
    apply_plot_theme(fig, "Night vs day refund rate", height=390)
    st.plotly_chart(fig, use_container_width=True)


def render_repeat_section(data: dict[str, pd.DataFrame]) -> None:
    """Render repeat-customer summary and distribution."""
    repeat = data["repeat_user_level"]
    repeat_count = int(repeat["is_repeat_customer"].sum())
    one_time_count = len(repeat) - repeat_count
    repeat_rate = repeat_count / len(repeat) * 100.0

    metric_row(
        [
            (
                "Night repeat rate",
                f"{repeat_rate:.2f}%",
                "Customers with 2+ night orders / customers with 1+.",
            ),
            (
                "Repeat customers",
                f"{repeat_count:,}",
                "Customers with at least two post-launch night orders.",
            ),
            (
                "One-time customers",
                f"{one_time_count:,}",
                "Customers with exactly one post-launch night order.",
            ),
        ]
    )

    figure = go.Figure(
        data=[
            go.Pie(
                labels=["Repeat", "One-time"],
                values=[repeat_count, one_time_count],
                hole=0.64,
                marker_colors=["#3155D9", "#CBD5E1"],
                textinfo="label+percent",
            )
        ]
    )
    figure.update_traces(
        hovertemplate=(
            "<b>%{label}</b><br>Customers: %{value:,}<br>"
            "%{percent}<extra></extra>"
        )
    )
    figure.update_layout(
        height=390,
        legend=dict(orientation="h", y=-0.08),
    )
    apply_plot_theme(figure, "Night repeat customer mix", height=390)
    st.plotly_chart(figure, use_container_width=True)


def render_experiment_section(data: dict[str, pd.DataFrame]) -> None:
    """Render experiment averages, lift, p-value, and user distribution."""
    results = data["experiment_results"].copy()
    user_level = data["experiment_user_level"].copy()

    treatment = results.loc[
        results["experiment_group"].eq("free_delivery")
    ].iloc[0]
    control = results.loc[
        results["experiment_group"].eq("control")
    ].iloc[0]

    metric_row(
        [
            (
                "Treatment average",
                f"{treatment['average_night_orders_per_user']:.4f}",
                "Night orders per assigned treatment user.",
            ),
            (
                "Control average",
                f"{control['average_night_orders_per_user']:.4f}",
                "Night orders per assigned control user.",
            ),
            (
                "Percentage lift",
                f"{treatment['percentage_lift']:.2f}%",
                "Treatment average / control average - 1.",
            ),
        ]
        ,
        deltas=[None, None, ("Lift", "normal")],
    )
    significance = (
        "Statistically significant at the 5% level"
        if treatment["welch_p_value"] < 0.05
        else "Not statistically significant at the 5% level"
    )
    st.caption(
        f"{significance} | Welch p-value: "
        f"{treatment['welch_p_value']:.3e} | "
        f"Welch t-statistic: {treatment['welch_t_statistic']:.3f}. "
        "This comparison indicates association, not proof of causality."
    )

    chart_columns = st.columns(2)
    fig = px.bar(
        results,
        x="experiment_group",
        y="average_night_orders_per_user",
        text_auto=".4f",
        color="experiment_group",
        color_discrete_map={
            "free_delivery": "#3155D9",
            "control": "#94A3B8",
        },
    )
    fig.update_traces(
        hovertemplate="<b>%{x}</b><br>Night orders/user: %{y:.4f}<extra></extra>"
    )
    fig.update_yaxes(title_text="Night orders per assigned user")
    fig.update_xaxes(title_text="")
    fig.update_layout(height=380, bargap=0.38)
    apply_plot_theme(fig, "Experiment average by group", height=380)
    chart_columns[0].plotly_chart(fig, use_container_width=True)

    fig_dist = px.box(
        user_level,
        x="experiment_group",
        y="night_order_count",
        color="experiment_group",
        points=False,
        color_discrete_map={
            "free_delivery": "#3155D9",
            "control": "#94A3B8",
        },
    )
    fig_dist.update_traces(
        hovertemplate="<b>%{x}</b><br>Night orders/user: %{y}<extra></extra>"
    )
    fig_dist.update_yaxes(title_text="Night orders per user")
    fig_dist.update_xaxes(title_text="")
    fig_dist.update_layout(height=380)
    apply_plot_theme(
        fig_dist,
        "User-level night-order distribution",
        height=380,
    )
    chart_columns[1].plotly_chart(fig_dist, use_container_width=True)


def render_store_night_section(
    data: dict[str, pd.DataFrame],
    selected_cities: list[str],
) -> None:
    """Render store-night fixed-cost summary."""
    grid = data["store_night_grid"].copy()
    if selected_cities:
        grid = grid.loc[grid["city"].isin(selected_cities)]
    if grid.empty:
        st.warning("No store-night rows match the selected city filter.")
        return

    store_count = grid["store_id"].nunique()
    night_count = grid["calendar_night"].nunique()
    fixed_cost = grid["fixed_night_store_cost"].sum()
    zero_order_nights = int(grid["night_order_count"].eq(0).sum())

    metric_row(
        [
            (
                "Store-night combinations",
                f"{len(grid):,}",
                "Complete enabled store × calendar-night grid.",
            ),
            (
                "Fixed night-store cost",
                format_indian_currency(fixed_cost),
                "Every grid row uses the store-night cost.",
            ),
            (
                "Zero-order store-nights",
                f"{zero_order_nights:,}",
                "Grid rows with no night orders.",
            ),
        ]
    )
    st.caption(
        f"{store_count} enabled stores × {night_count} calendar nights."
    )

    city_cost = (
        grid.groupby("city", as_index=False)["fixed_night_store_cost"]
        .sum()
        .sort_values("fixed_night_store_cost")
    )
    fig = px.bar(
        city_cost,
        x="fixed_night_store_cost",
        y="city",
        orientation="h",
        text_auto=".0f",
        color_discrete_sequence=["#3155D9"],
    )
    fig.update_traces(
        hovertemplate="<b>%{y}</b><br>Fixed cost: ₹%{x:,.0f}<extra></extra>"
    )
    fig.update_xaxes(title_text="Fixed cost (₹)")
    fig.update_yaxes(title_text="")
    fig.update_layout(height=390)
    apply_plot_theme(
        fig,
        "Fixed night-store cost by city",
        height=390,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_validation(data: dict[str, pd.DataFrame]) -> None:
    """Render the Phase 3 validation status table."""
    validation = data["validation"].copy()
    status_counts = validation["status"].value_counts()
    metric_row(
        [
            (
                "PASS",
                f"{int(status_counts.get('PASS', 0))}",
                "Validation checks with no failure.",
            ),
            (
                "WARNING",
                f"{int(status_counts.get('WARNING', 0))}",
                "Validation checks with a warning.",
            ),
            (
                "FAIL",
                f"{int(status_counts.get('FAIL', 0))}",
                "Validation checks with a failure.",
            ),
        ]
    )
    st.dataframe(
        validation,
        use_container_width=True,
        hide_index=True,
        height=460,
        column_config={
            "check_name": st.column_config.TextColumn(
                "Check",
                width="large",
            ),
            "status": st.column_config.TextColumn(
                "Status",
                width="small",
            ),
            "failure_count": st.column_config.NumberColumn(
                "Failure count",
                format="%d",
                width="small",
            ),
            "details": st.column_config.TextColumn(
                "Details",
                width="large",
            ),
        },
    )


def render_answer_table(data: dict[str, pd.DataFrame]) -> None:
    """Render the 12 answer table in an expandable section."""
    answer_table = data["answer_table"].sort_values("question_number")
    st.dataframe(
        answer_table,
        use_container_width=True,
        hide_index=True,
        height=520,
        column_config={
            "question_number": st.column_config.NumberColumn(
                "No.",
                format="%d",
                width="small",
            ),
            "question": st.column_config.TextColumn(
                "Question",
                width="large",
            ),
            "answer": st.column_config.TextColumn(
                "Answer",
                width="large",
            ),
            "calculation_or_query": st.column_config.TextColumn(
                "Calculation / query",
                width="large",
            ),
            "validation_note": st.column_config.TextColumn(
                "Validation note",
                width="large",
            ),
        },
    )


def main() -> None:
    """Build the dashboard UI."""
    st.set_page_config(
        page_title="Zippto Night Owl",
        page_icon="🦉",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        html, body, [class*="css"] {
            font-family: Arial, sans-serif;
        }
        [data-testid="stAppViewContainer"] {
            background: #F5F7FB;
        }
        [data-testid="stHeader"] {
            background: rgba(245, 247, 251, 0.92);
        }
        .block-container {
            padding-top: 1.25rem;
            padding-bottom: 2.5rem;
            max-width: 1500px;
        }
        [data-testid="stSidebar"] {
            background: #0B1830;
        }
        [data-testid="stSidebar"] * {
            color: #E8EDF6;
        }
        [data-testid="stSidebar"] [data-baseweb="select"] > div,
        [data-testid="stSidebar"] [data-baseweb="base-input"] {
            background: #162A4A;
            border-color: #31476A;
        }
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {
            color: #A8B6CB;
        }
        .hero {
            background: linear-gradient(110deg, #0B1830 0%, #173B72 72%, #3155D9 100%);
            border-radius: 18px;
            padding: 30px 34px;
            margin-bottom: 22px;
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.16);
        }
        .hero-kicker {
            color: #A9C5FF;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            margin-bottom: 8px;
        }
        .hero-title {
            color: #FFFFFF;
            font-size: 2.25rem;
            font-weight: 750;
            line-height: 1.15;
            margin: 0;
        }
        .hero-subtitle {
            color: #DCE8FF;
            font-size: 1.05rem;
            margin-top: 8px;
        }
        .section-header {
            border-left: 4px solid #3155D9;
            padding-left: 14px;
            margin: 28px 0 14px 0;
        }
        .section-header h2 {
            color: #0F172A;
            font-size: 1.35rem;
            font-weight: 720;
            margin: 0;
        }
        .section-header p {
            color: #64748B;
            font-size: 0.92rem;
            margin: 4px 0 0 0;
        }
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #3155D9;
            border-radius: 14px;
            padding: 18px 20px;
            min-height: 128px;
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.07);
        }
        [data-testid="stMetricLabel"] {
            color: #475569;
            font-size: 0.86rem;
            font-weight: 650;
        }
        [data-testid="stMetricValue"] {
            color: #0F172A;
            font-size: 1.7rem;
        }
        [data-testid="stMetricDelta"] {
            font-size: 0.78rem;
            font-weight: 700;
        }
        .insight-card {
            background: #EAF1FF;
            border: 1px solid #C7D7FF;
            border-left: 4px solid #3155D9;
            border-radius: 12px;
            color: #1E293B;
            padding: 14px 18px;
            margin: 14px 0 8px 0;
            line-height: 1.55;
        }
        .insight-label {
            color: #3155D9;
            font-size: 0.72rem;
            font-weight: 750;
            letter-spacing: 0.10em;
            margin-bottom: 4px;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            overflow: hidden;
        }
        [data-testid="stExpander"] {
            border: 1px solid #DCE3EF;
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <div class="hero-kicker">BUSINESS ANALYTICS • INDIA AI OPEN</div>
            <div class="hero-title">Zippto Night Owl</div>
            <div class="hero-subtitle">
                Are Late-Night Orders Making or Losing Money?
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        data = prepare_data(load_dashboard_data())
    except (
        FileNotFoundError,
        KeyError,
        OSError,
        UnicodeDecodeError,
        pd.errors.ParserError,
        ValueError,
    ) as error:
        st.error(f"Dashboard data error: {error}")
        st.stop()

    city_options = sorted(
        data["city_profitability"]["city"].dropna().unique().tolist()
    )
    st.sidebar.header("Dashboard filters")
    selected_cities = st.sidebar.multiselect(
        "City filter",
        options=city_options,
        default=city_options,
        help="Applies to city charts and hourly volume.",
    )
    period_filter = st.sidebar.selectbox(
        "Period filter",
        options=["All", "Night", "Day"],
        index=0,
        help="Applies to Night vs Day and refund charts.",
    )

    st.sidebar.markdown("---")
    st.sidebar.caption(
        "All values load from Phase 3 aggregated files or "
        "Phase 2 processed data."
    )

    section_header(
        "Executive KPIs",
        "Core post-launch performance indicators",
    )
    render_kpis(data)

    section_header(
        "Night vs Day performance",
        "Compare order volume, value, service, and profitability",
    )
    render_night_day_comparison(data, period_filter)

    section_header(
        "City performance",
        "Profitability and net-GMV ranking by city",
    )
    render_city_charts(data, selected_cities)

    section_header(
        "Hourly night order volume",
        "Orders placed from 00:00 to 04:00 IST",
    )
    render_hourly_chart(data, selected_cities)

    section_header(
        "Refund performance",
        "Refund rate attributed to the original delivered order",
    )
    render_refund_chart(data, period_filter)

    section_header(
        "Night repeat customers",
        "Customer repeat activity after launch",
    )
    render_repeat_section(data)

    section_header(
        "Free-delivery experiment",
        "User-level comparison with Welch statistical test",
    )
    render_experiment_section(data)

    section_header(
        "Store-night fixed cost",
        "Complete enabled store × calendar-night grid",
    )
    render_store_night_section(data, selected_cities)

    section_header(
        "Data validation status",
        "Phase 3 checks and failure counts",
    )
    render_validation(data)

    with st.expander("All 12 business answers"):
        render_answer_table(data)


if __name__ == "__main__":
    main()
