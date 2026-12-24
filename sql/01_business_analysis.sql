-- Zippto Night Owl - Business analysis queries
-- Run these queries in DuckDB after setting the project directory.
-- The Python script also calculates the Welch p-value with scipy.

-- Question 1: total delivered orders after cleaning
SELECT COUNT(*) AS delivered_order_count
FROM read_csv_auto('data/processed/cleaned_orders.csv');

-- Question 2: net GMV by city since launch, ranked
WITH cleaned AS (
    SELECT
        order_id,
        normalized_city AS city,
        CAST(created_at_ist AS TIMESTAMPTZ)
            AT TIME ZONE 'Asia/Kolkata' AS created_at_ist,
        gmv
    FROM read_csv_auto('data/processed/cleaned_orders.csv')
),
refunds AS (
    SELECT original_order_id, gmv
    FROM read_csv_auto('data/processed/refunds.csv')
),
delivered_gmv AS (
    SELECT city, SUM(gmv) AS gmv
    FROM cleaned
    WHERE created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
    GROUP BY city
),
refund_gmv AS (
    SELECT c.city, SUM(r.gmv) AS gmv
    FROM refunds r
    JOIN cleaned c ON r.original_order_id = c.order_id
    WHERE c.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
    GROUP BY c.city
),
net_gmv AS (
    SELECT city, gmv FROM delivered_gmv
    UNION ALL
    SELECT city, gmv FROM refund_gmv
)
SELECT
    city,
    SUM(gmv) AS net_gmv,
    RANK() OVER (ORDER BY SUM(gmv) DESC) AS city_rank
FROM net_gmv
GROUP BY city
ORDER BY city_rank, city;

-- Question 3: night-order share since launch
WITH cleaned AS (
    SELECT
        CAST(created_at_ist AS TIMESTAMPTZ)
            AT TIME ZONE 'Asia/Kolkata' AS created_at_ist
    FROM read_csv_auto('data/processed/cleaned_orders.csv')
),
post_launch AS (
    SELECT
        created_at_ist,
        EXTRACT(HOUR FROM created_at_ist) < 4 AS is_night
    FROM cleaned
    WHERE created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
)
SELECT
    COUNT(*) FILTER (WHERE is_night) * 100.0 / COUNT(*) AS night_share_percent
FROM post_launch;

-- Question 4: night and day average order value
WITH cleaned AS (
    SELECT
        gmv,
        CAST(created_at_ist AS TIMESTAMPTZ)
            AT TIME ZONE 'Asia/Kolkata' AS created_at_ist
    FROM read_csv_auto('data/processed/cleaned_orders.csv')
),
post_launch AS (
    SELECT
        gmv,
        CASE
            WHEN EXTRACT(HOUR FROM created_at_ist) < 4 THEN 'Night'
            ELSE 'Day'
        END AS period
    FROM cleaned
    WHERE created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
)
SELECT period, SUM(gmv) / COUNT(*) AS average_order_value
FROM post_launch
GROUP BY period;

-- Question 5: night and day on-time percentage
WITH cleaned AS (
    SELECT
        delivered_minutes,
        promised_minutes,
        CAST(created_at_ist AS TIMESTAMPTZ)
            AT TIME ZONE 'Asia/Kolkata' AS created_at_ist
    FROM read_csv_auto('data/processed/cleaned_orders.csv')
),
post_launch AS (
    SELECT
        delivered_minutes,
        promised_minutes,
        CASE
            WHEN EXTRACT(HOUR FROM created_at_ist) < 4 THEN 'Night'
            ELSE 'Day'
        END AS period
    FROM cleaned
    WHERE created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
)
SELECT
    period,
    COUNT(*) FILTER (
        WHERE delivered_minutes <= promised_minutes
    ) * 100.0 / COUNT(*) AS on_time_percent
FROM post_launch
GROUP BY period;

-- Question 6: night and day contribution margin per order
WITH cleaned AS (
    SELECT
        store_id,
        gmv,
        discount,
        delivery_fee,
        CAST(created_at_ist AS TIMESTAMPTZ)
            AT TIME ZONE 'Asia/Kolkata' AS created_at_ist
    FROM read_csv_auto('data/processed/cleaned_orders.csv')
),
post_launch AS (
    SELECT
        store_id,
        gmv,
        discount,
        delivery_fee,
        created_at_ist,
        EXTRACT(HOUR FROM created_at_ist) AS ist_hour,
        CASE
            WHEN EXTRACT(HOUR FROM created_at_ist) < 4 THEN 'Night'
            ELSE 'Day'
        END AS period
    FROM cleaned
    WHERE created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
),
costs AS (
    SELECT
        gross_margin_on_goods,
        packaging_cost_per_order,
        night_store_cost_per_store_per_night_inr
    FROM read_json_auto('data/raw/cost_sheet.json')
),
order_financials AS (
    SELECT
        p.*,
        c.gross_margin_on_goods * (p.gmv - p.discount)
            + p.delivery_fee AS net_revenue,
        r.rider_cost_per_order
    FROM post_launch p
    JOIN read_csv_auto('data/raw/cost_rider_by_hour.csv') r
        ON p.ist_hour = r.hour
    CROSS JOIN costs c
),
date_bounds AS (
    SELECT
        DATE '2026-09-28' AS launch_date,
        CAST(MAX(created_at_ist) AS DATE) AS max_date
    FROM post_launch
),
grid AS (
    SELECT
        s.store_id,
        b.launch_date + day_offset * INTERVAL '1 day' AS calendar_night
    FROM read_csv_auto('data/raw/stores.csv') s
    CROSS JOIN date_bounds b
    CROSS JOIN generate_series(
        0,
        date_diff('day', b.launch_date, b.max_date)
    ) AS t(day_offset)
    WHERE s.night_enabled
),
fixed_cost AS (
    SELECT
        COUNT(*) * MAX(c.night_store_cost_per_store_per_night_inr)
            AS night_store_cost
    FROM grid
    CROSS JOIN costs c
),
period_totals AS (
    SELECT
        period,
        COUNT(*) AS order_count,
        SUM(net_revenue) AS net_revenue,
        SUM(rider_cost_per_order) AS rider_cost,
        COUNT(*) * c.packaging_cost_per_order AS packaging_cost
    FROM order_financials
    CROSS JOIN costs c
    GROUP BY period, c.packaging_cost_per_order
)
SELECT
    p.period,
    p.net_revenue - p.rider_cost - p.packaging_cost
        - CASE WHEN p.period = 'Night' THEN f.night_store_cost ELSE 0 END
        AS total_contribution_margin,
    (
        p.net_revenue - p.rider_cost - p.packaging_cost
        - CASE WHEN p.period = 'Night' THEN f.night_store_cost ELSE 0 END
    ) / p.order_count AS contribution_margin_per_order
FROM period_totals p
CROSS JOIN fixed_cost f;

-- Question 7: city with the most negative night CM per order
WITH cleaned AS (
    SELECT
        store_id,
        normalized_city AS city,
        gmv,
        discount,
        delivery_fee,
        CAST(created_at_ist AS TIMESTAMPTZ)
            AT TIME ZONE 'Asia/Kolkata' AS created_at_ist
    FROM read_csv_auto('data/processed/cleaned_orders.csv')
),
post_launch AS (
    SELECT
        *,
        EXTRACT(HOUR FROM created_at_ist) AS ist_hour
    FROM cleaned
    WHERE created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
),
costs AS (
    SELECT
        gross_margin_on_goods,
        packaging_cost_per_order,
        night_store_cost_per_store_per_night_inr
    FROM read_json_auto('data/raw/cost_sheet.json')
),
night_orders AS (
    SELECT
        p.city,
        c.gross_margin_on_goods * (p.gmv - p.discount)
            + p.delivery_fee AS net_revenue,
        r.rider_cost_per_order
    FROM post_launch p
    JOIN read_csv_auto('data/raw/cost_rider_by_hour.csv') r
        ON p.ist_hour = r.hour
    CROSS JOIN costs c
    WHERE p.ist_hour < 4
),
date_bounds AS (
    SELECT
        DATE '2026-09-28' AS launch_date,
        CAST(MAX(created_at_ist) AS DATE) AS max_date
    FROM post_launch
),
city_grid AS (
    SELECT
        s.city,
        s.store_id,
        b.launch_date + day_offset * INTERVAL '1 day' AS calendar_night
    FROM read_csv_auto('data/raw/stores.csv') s
    CROSS JOIN date_bounds b
    CROSS JOIN generate_series(
        0,
        date_diff('day', b.launch_date, b.max_date)
    ) AS t(day_offset)
    WHERE s.night_enabled
),
city_fixed AS (
    SELECT
        g.city,
        COUNT(*) * c.night_store_cost_per_store_per_night_inr AS fixed_cost
    FROM city_grid g
    CROSS JOIN costs c
    GROUP BY g.city, c.night_store_cost_per_store_per_night_inr
),
city_night AS (
    SELECT
        city,
        COUNT(*) AS order_count,
        SUM(net_revenue) AS net_revenue,
        SUM(rider_cost_per_order) AS rider_cost,
        COUNT(*) * c.packaging_cost_per_order AS packaging_cost
    FROM night_orders
    CROSS JOIN costs c
    GROUP BY city, c.packaging_cost_per_order
)
SELECT
    c.city,
    (
        c.net_revenue - c.rider_cost - c.packaging_cost - f.fixed_cost
    ) / c.order_count AS night_cm_per_order
FROM city_night c
JOIN city_fixed f USING (city)
ORDER BY night_cm_per_order
LIMIT 1;

-- Question 8: night repeat rate
WITH cleaned AS (
    SELECT
        customer_id,
        CAST(created_at_ist AS TIMESTAMPTZ)
            AT TIME ZONE 'Asia/Kolkata' AS created_at_ist
    FROM read_csv_auto('data/processed/cleaned_orders.csv')
),
customer_counts AS (
    SELECT customer_id, COUNT(*) AS night_order_count
    FROM cleaned
    WHERE
        created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
        AND EXTRACT(HOUR FROM created_at_ist) < 4
    GROUP BY customer_id
)
SELECT
    COUNT(*) FILTER (WHERE night_order_count >= 2) * 100.0
        / COUNT(*) AS night_repeat_rate_percent
FROM customer_counts;

-- Question 9: night and day refund rates
WITH cleaned AS (
    SELECT
        order_id,
        gmv,
        CAST(created_at_ist AS TIMESTAMPTZ)
            AT TIME ZONE 'Asia/Kolkata' AS created_at_ist
    FROM read_csv_auto('data/processed/cleaned_orders.csv')
),
refunds AS (
    SELECT original_order_id, gmv
    FROM read_csv_auto('data/processed/refunds.csv')
),
original_context AS (
    SELECT
        order_id,
        gmv,
        created_at_ist,
        CASE
            WHEN EXTRACT(HOUR FROM created_at_ist) < 4 THEN 'Night'
            ELSE 'Day'
        END AS period
    FROM cleaned
),
delivered_gmv AS (
    SELECT period, SUM(gmv) AS delivered_gmv
    FROM original_context
    WHERE created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
    GROUP BY period
),
refund_gmv AS (
    SELECT
        o.period,
        ABS(SUM(r.gmv)) AS absolute_refund_gmv
    FROM refunds r
    JOIN original_context o ON r.original_order_id = o.order_id
    WHERE o.created_at_ist >= TIMESTAMP '2026-09-28 00:00:00'
    GROUP BY o.period
)
SELECT
    d.period,
    r.absolute_refund_gmv * 100.0 / d.delivered_gmv AS refund_rate_percent
FROM delivered_gmv d
LEFT JOIN refund_gmv r USING (period);

-- Question 10: exact duplicate rows and repeated-ID extras
WITH raw AS (
    SELECT *
    FROM read_csv_auto('data/raw/orders.csv')
),
raw_count AS (
    SELECT COUNT(*) AS row_count FROM raw
),
distinct_rows AS (
    SELECT COUNT(*) AS row_count
    FROM (SELECT DISTINCT * FROM raw)
),
distinct_order_ids AS (
    SELECT COUNT(DISTINCT order_id) AS row_count FROM raw
)
SELECT
    r.row_count - d.row_count AS exact_duplicate_rows,
    d.row_count - o.row_count AS repeated_id_extras_after_exact_dedup,
    r.row_count - o.row_count AS total_rows_removed
FROM raw_count r
CROSS JOIN distinct_rows d
CROSS JOIN distinct_order_ids o;

-- Question 11: raw rows stamped in UTC
SELECT COUNT(*) AS utc_raw_row_count
FROM read_csv(
    'data/raw/orders.csv',
    types = {'created_at': 'VARCHAR'}
)
WHERE ends_with(created_at, 'Z');

-- Question 12: experiment averages and lift
WITH assignment AS (
    SELECT customer_id, experiment_group
    FROM read_csv_auto('data/raw/experiment_assignment.csv')
),
night_counts AS (
    SELECT customer_id, COUNT(*) AS night_order_count
    FROM read_csv_auto('data/processed/cleaned_orders.csv')
    WHERE
        CAST(created_at_ist AS TIMESTAMPTZ)
            AT TIME ZONE 'Asia/Kolkata'
            >= TIMESTAMP '2026-09-28 00:00:00'
        AND EXTRACT(
            HOUR FROM
            CAST(created_at_ist AS TIMESTAMPTZ)
                AT TIME ZONE 'Asia/Kolkata'
        ) < 4
    GROUP BY customer_id
),
user_level AS (
    SELECT
        a.experiment_group,
        COALESCE(n.night_order_count, 0) AS night_order_count
    FROM assignment a
    LEFT JOIN night_counts n USING (customer_id)
),
group_stats AS (
    SELECT
        experiment_group,
        COUNT(*) AS assigned_user_count,
        SUM(night_order_count) AS total_night_orders,
        AVG(night_order_count) AS average_night_orders_per_user
    FROM user_level
    GROUP BY experiment_group
)
SELECT
    experiment_group,
    assigned_user_count,
    total_night_orders,
    average_night_orders_per_user
FROM group_stats;

-- Welch's t-test p-value is calculated in src/03_analyze_business.py
-- from the two user-level arrays because scipy provides the statistical test.
