from __future__ import annotations

import polars as pl

from i2i import retrieval
from i2i.graph import graph_pool
from i2i.neighbors import similar_buyers
from i2i.schema import ANCHOR, DAY_US, ITEM, KEY, MARKET, REQUEST, TIME, USER

from .cross_region import DETAILS, cross_region

SOURCES = (
    "baseline",
    "covisitation",
    "history_anchor",
    "buyer_overlap",
    "graph",
    "archive",
    "cross_region",
)
H = DAY_US // 24
X = pl.col


def _numbered(frame: pl.DataFrame) -> pl.DataFrame:
    """Присвоить позиции внутри источника, разрешая равенство оценок по меньшему item_id."""
    return frame.sort([REQUEST, "value", ITEM], descending=[False, True, False]).with_columns(
        rank=pl.int_range(1, pl.len() + 1, dtype=pl.UInt32).over(REQUEST)
    )


def _prepare(history, catalog, requests):
    """Проверить опоры и разделить прошлые события и действия с активными объявлениями."""
    if catalog[ITEM].n_unique() != len(catalog) or requests[REQUEST].n_unique() != len(requests):
        raise ValueError("input catalog item or request keys are not unique")
    if requests.filter(X("anchor_view_offset_us") >= 0).height:
        raise ValueError("anchor at or after cutoff")
    active = catalog.select(ITEM, *MARKET, "location_id").drop_nulls(MARKET)
    query = (
        requests.select(REQUEST, USER, "anchor_item_id", "anchor_view_offset_us")
        .join(active, left_on="anchor_item_id", right_on=ITEM, how="inner", validate="m:1")
        .sort(REQUEST)
        .with_row_index("qid")
        .rename({"anchor_view_offset_us": "anchor_us"})
    )
    if len(query) != len(requests):
        raise ValueError("missing active anchor")
    if len(query[MICRO].unique()) != 1 or len(active[MICRO].unique()) != 1:
        raise ValueError("run one complete microcategory at a time")
    past = history.filter(
        (X(TIME) < 0)
        & X("event_type").is_in(["view", "favorite", "first_text_message"])
        & (X(MICRO) == query[MICRO][0])
    ).select(USER, ITEM, TIME, "event_type", *MARKET)
    scoped = (
        past.select(USER, ITEM, TIME, "event_type")
        .join(active.select(ITEM, *MARKET), on=ITEM, how="inner", validate="m:1")
        .with_columns(
            X("event_type")
            .replace_strict(
                {"view": 0, "favorite": 1, "first_text_message": 2}, return_dtype=pl.UInt8
            )
            .alias("kind")
        )
        .rename({TIME: "ts"})
        .drop("event_type")
    )
    return past, scoped, active, query


MICRO = "microcat_id"


def _legal(frame, queries, catalog, prior):
    """Оставить активные альтернативы нужного региона и микрокатегории без прошлых контактов."""
    return (
        frame.join(
            queries.select(REQUEST, USER, "anchor_item_id", *MARKET),
            on=REQUEST,
            validate="m:1",
        )
        .filter(X(ITEM) != X("anchor_item_id"))
        .join(catalog.select(ITEM, *MARKET), on=[ITEM, *MARKET], how="semi")
        .join(prior, on=[USER, ITEM], how="anti")
        .select(*frame.columns)
    )


def build_union(history, catalog, requests, *, prior=None, cap=50):
    """Собрать уникальные пары запроса и объявления из семи источников.

    Лимит cap действует отдельно для каждого источника. Признаки сохраняют сведения о пересечениях списков.
    """

    if cap < 1:
        raise ValueError("positive per-source limit required")
    if prior is None:
        prior = (
            history.filter((X(TIME) < 0) & (X("event_type") == "first_text_message"))
            .select(USER, ITEM)
            .unique()
        )
    prior = prior.select(USER, ITEM).unique()
    past, events, active, qs = _prepare(history, catalog, requests)
    ids = qs.select("qid", REQUEST)

    def convert(x, col):
        """Связать внутренний номер запроса с request_id и привести оценку к общей схеме."""
        return (
            x.select("qid", ITEM, X(col).cast(pl.Float32).alias("value"))
            .join(ids, on="qid", validate="m:1")
            .select(*KEY, "value")
        )

    personal = retrieval._personal(events, qs)
    items = retrieval._popularity(events, active)
    popularity = retrieval._popular_pool(items, qs, personal)
    first = (
        pl.concat([popularity, personal.select("qid", ITEM)])
        .unique()
        .join(items.select(ITEM, "popularity", "views_day", "contacts_day"), on=ITEM)
        .join(
            personal.select("qid", ITEM, "user_views", "user_favorites", "user_age"),
            on=["qid", ITEM],
            how="left",
        )
        .with_columns(
            baseline=(
                X("popularity") * 0.65
                + X("user_views").fill_null(0).log1p() * 1.5
                + 5 * (X("user_favorites").fill_null(0) > 0)
                + pl.when(X("user_age").is_not_null())
                .then(4 / (1 + X("user_age") / 8))
                .otherwise(0)
            )
        )
    )
    alt = (
        personal.join(qs.select("qid", "anchor_item_id"), on="qid")
        .filter((X(ITEM) != X("anchor_item_id")) & (X("user_views") > 0))
        .sort(["qid", "user_age", ITEM])
        .with_columns(alt=pl.int_range(1, pl.len() + 1).over("qid"))
        .filter(X("alt") <= 3)
        .select("qid", X(ITEM).alias("seed"), "alt", "user_age")
    )
    anchors = pl.concat(
        [qs.select("anchor_item_id"), alt.select(X("seed").alias("anchor_item_id"))]
    ).unique()
    pairs = retrieval._neighbors(events, anchors, items)
    covis = qs.select("qid", "anchor_item_id").join(pairs, on="anchor_item_id")
    alternatives = (
        alt.join(pairs, left_on="seed", right_on="anchor_item_id")
        .with_columns(weight=X("co_similarity") / (X("alt") + X("user_age") / 48).sqrt())
        .group_by("qid", ITEM)
        .agg(X("weight").sum().alias("weight"))
    )
    buyer = similar_buyers(events, qs, personal)
    graph = graph_pool(events, qs, personal)
    archive = personal.filter((X("user_age") >= 168) & (~X("contacted"))).with_columns(
        weight=(1 + 0.5 * X("user_views").log1p() + 3 * (X("user_favorites") > 0))
        / (1 + X("user_age") / 168).sqrt()
    )
    candidates = [
        convert(first, "baseline"),
        convert(covis, "co_similarity"),
        convert(alternatives, "weight"),
        convert(buyer, "peer_score"),
        convert(graph, "graph_score"),
        convert(archive, "weight"),
    ]
    pool = (
        qs.select(REQUEST).head(0).with_columns(pl.lit(None, dtype=active.schema[ITEM]).alias(ITEM))
    )
    signals = []
    for name, cand in zip(SOURCES[:6], candidates):
        legal = _numbered(_legal(cand, qs, active, prior))
        # Граф и архив тратят лимит на новые ID, но признаки сохраняются для всех совпадений.
        new = legal.join(pool, on=KEY, how="anti") if name in ("graph", "archive") else legal
        new = new.sort([REQUEST, "rank", ITEM]).filter(pl.int_range(pl.len()).over(REQUEST) < cap)
        pool = pl.concat([pool, new.select(KEY)]).unique()
        signals.append(_features(name, legal))
    extra = cross_region(
        past,
        active,
        qs.select(REQUEST, USER, X("anchor_item_id").alias(ANCHOR), "region_id"),
        prior,
        pool,
    )
    legal = _legal(extra, qs, active, prior).rename({"pre_rank": "rank"})
    new = (
        legal.join(pool, on=KEY, how="anti")
        .sort([REQUEST, "rank", ITEM])
        .filter(pl.int_range(pl.len()).over(REQUEST) < cap)
    )
    pool = pl.concat([pool, new.select(KEY)]).unique()
    signals.append(_features("cross_region", legal).join(legal.select(*KEY, *DETAILS), on=KEY))
    for f in signals:
        pool = pool.join(f, on=KEY, how="left", validate="1:1")
    pool = pool.with_columns(
        source_count=pl.sum_horizontal(
            [X(f"{n}_rank").is_not_null().cast(pl.UInt8) for n in SOURCES]
        ),
        best_source_rank=pl.min_horizontal([X(f"{n}_rank") for n in SOURCES]),
        source_rrf=pl.sum_horizontal(
            [
                pl.when(X(f"{n}_rank").is_not_null()).then(1 / (20 + X(f"{n}_rank"))).otherwise(0)
                for n in SOURCES
            ]
        ).cast(pl.Float32),
    )

    pool = pool.join(
        qs.select(REQUEST, "qid", "anchor_us", X("location_id").alias("anchor_loc")),
        on=REQUEST,
        validate="m:1",
    )
    pool = (
        pool.join(items.drop(*MARKET), on=ITEM, how="left", validate="m:1")
        .join(personal.drop("contacted"), on=["qid", ITEM], how="left", validate="1:1")
        .with_columns(
            same_location=(X("location_id") == X("anchor_loc")).cast(pl.Float32),
            age_anchor=(-X("anchor_us") / H).cast(pl.Float32),
        )
        .drop("qid", "anchor_us", "anchor_loc", "location_id")
    )
    if pool.select(KEY).n_unique() != len(pool):
        raise RuntimeError("duplicates in union")
    if _legal(pool.select(KEY), qs, active, prior).height != len(pool):
        raise RuntimeError("illegal candidates in union")
    return pool.sort([REQUEST, "source_rrf", ITEM], descending=[False, True, False])


def _features(name, frame):
    """Сохранить ранг, оценку и её отношение к максимуму данного источника в запросе."""
    frm = frame.with_columns(maximum=X("value").max().over(REQUEST))
    return frm.select(
        *KEY,
        X("rank").cast(pl.Float32).alias(f"{name}_rank"),
        X("value").cast(pl.Float32).alias(f"{name}_score"),
        pl.when(X("maximum") > 0)
        .then(X("value") / X("maximum"))
        .otherwise(0)
        .cast(pl.Float32)
        .alias(f"{name}_relative"),
    )
