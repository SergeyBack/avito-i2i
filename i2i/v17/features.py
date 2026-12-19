from __future__ import annotations

import polars as pl

from i2i.schema import ITEM, KEY, REQUEST

X = pl.col

EXTRA = (
    "context_own_view_share",
    "context_own_age_gap",
    "context_favorite_age_gap",
    "context_contacts_gap",
    "context_daily_conversion",
    "context_daily_conversion_best",
    "context_graph_gap",
    "context_graph_share",
    "context_rrf_gap",
)
REQUIRED = (
    "user_views",
    "user_age",
    "favorite_age",
    "contacts_day",
    "views_day",
    "graph_score",
    "source_rrf",
)


def _safe(n, d):
    """Вернуть долю при положительном знаменателе и пропуск в остальных случаях."""
    return pl.when(d > 0).then(n / d).otherwise(None)


def add_context(frame):
    """Добавить девять признаков положения кандидата среди альтернатив того же запроса."""

    missing = set(REQUIRED) - set(frame.columns)
    if missing:
        raise ValueError(f"request-relative feature inputs missing: {sorted(missing)}")
    x = {n: X(n).cast(pl.Float32).fill_nan(None) for n in REQUIRED}
    v, a, f, c, d, g, s = (x[n] for n in REQUIRED)
    conversion = (c / (d + 5)).alias("context_daily_conversion")
    graph_nonnegative = g.clip(lower_bound=0)
    z = frame.with_columns(conversion)
    conv = X("context_daily_conversion")
    attached = z.with_columns(
        _safe(v, v.sum().over(REQUEST)).alias("context_own_view_share"),
        (a - a.min().over(REQUEST)).alias("context_own_age_gap"),
        (f - f.min().over(REQUEST)).alias("context_favorite_age_gap"),
        (c - c.max().over(REQUEST)).alias("context_contacts_gap"),
        _safe(conv, conv.max().over(REQUEST)).alias("context_daily_conversion_best"),
        (g - g.max().over(REQUEST)).alias("context_graph_gap"),
        _safe(graph_nonnegative, graph_nonnegative.sum().over(REQUEST)).alias(
            "context_graph_share"
        ),
        (s - s.max().over(REQUEST)).alias("context_rrf_gap"),
    )
    if not attached.select(KEY).equals(frame.select(KEY)):
        raise ValueError("relative features changed exact key order")
    return attached


def names(schema):
    """Вернуть фиксированный порядок числовых и логических признаков без идентификаторов."""
    n = [
        c
        for c, tp in schema.items()
        if c not in (REQUEST, ITEM) and (tp.is_numeric() or tp == pl.Boolean)
    ]
    return sorted(set(n) | set(EXTRA))
