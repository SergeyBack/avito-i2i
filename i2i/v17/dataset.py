import polars as pl

from i2i.schema import DAY_US, ITEM, KEY, MARKET, REQUEST, TIME, USER

from .candidates import MICRO

META = [*MARKET, "location_id"]
ANCHOR = "anchor_item_id"
X = pl.col
MSG = "first_text_message"
SEQUENCE = ["seq_items", "seq_kind", "seq_age_h", "seq_gap_h", "seq_anchor"]


def mature_queries(past, catalog):
    """Выбрать последний просмотр за шесть часов для покупателя в каждой микрокатегории и регионе."""
    return (
        past.filter((X(TIME) >= -DAY_US // 4) & (X("event_type") == "view"))
        .select(USER, ITEM, TIME)
        .join(catalog.select(ITEM, *MARKET), on=ITEM, how="inner", validate="m:1")
        .sort([TIME, ITEM], descending=[True, False])
        .unique([USER, *MARKET], keep="first")
        .rename({ITEM: ANCHOR, TIME: "anchor_view_offset_us"})
        .with_columns(request_id=pl.format("r_{}_{}", USER, ANCHOR))
        .sort(REQUEST)
    )


def labels(future, catalog, queries, prior):
    """Найти уникальные первые контакты за следующие сутки с учётом каталога и исключений."""
    return (
        future.filter((X(TIME) >= 0) & (X(TIME) < DAY_US) & (X("event_type") == MSG))
        .select(USER, ITEM)
        .unique()
        .join(prior, on=[USER, ITEM], how="anti")
        .join(catalog.select(ITEM, *MARKET), on=ITEM, how="inner", validate="m:1")
        .join(
            queries.select(REQUEST, USER, ANCHOR, *MARKET),
            on=[USER, *MARKET],
            how="inner",
            validate="m:1",
        )
        .filter(X(ITEM) != X(ANCHOR))
        .select(KEY)
        .unique()
        .sort(KEY)
    )


def sequences(past, catalog, queries):
    """Вернуть до 32 последних действий в хронологическом порядке для входа GRU."""

    e = (
        past.filter(X(TIME) < 0)
        .select(USER, ITEM, TIME, "event_type")
        .join(queries.select(USER).unique(), on=USER, how="semi")
        .join(catalog.select(ITEM, *MARKET), on=ITEM, how="inner", validate="m:1")
        .join(queries.select(REQUEST, USER, *MARKET, ANCHOR), on=[USER, *MARKET], how="inner")
        .with_columns(
            kind=X("event_type").replace_strict(
                {"view": 1, "favorite": 2, MSG: 3}, return_dtype=pl.UInt8
            )
        )
        .sort([REQUEST, TIME, ITEM, "kind"], descending=[False, True, False, True])
        # Сначала берём последние 32 события, затем восстанавливаем порядок от старых к новым.
        .filter(pl.int_range(pl.len()).over(REQUEST) < 32)
        .sort([REQUEST, TIME, ITEM, "kind"])
        .with_columns(
            age=(-X(TIME) / (DAY_US / 24)).cast(pl.Float32),
            gap=((X(TIME) - X(TIME).shift(1).over(REQUEST)) / (DAY_US / 24))
            .fill_null(0)
            .cast(pl.Float32),
            anchor=(X(ITEM) == X(ANCHOR)).cast(pl.UInt8),
        )
        .group_by(REQUEST, maintain_order=True)
        .agg(
            X(ITEM).alias(SEQUENCE[0]),
            X("kind").alias(SEQUENCE[1]),
            X("age").alias(SEQUENCE[2]),
            X("gap").alias(SEQUENCE[3]),
            X("anchor").alias(SEQUENCE[4]),
        )
    )
    return queries.select(REQUEST).join(e, on=REQUEST, how="left", validate="1:1").sort(REQUEST)


def latest_catalog(past, cats=None):
    """Восстановить метаданные объявления по последнему событию до границы среза."""
    if cats is not None:
        known = past.filter(pl.col(MICRO).is_in(cats)).select(ITEM).unique()
        past = past.join(known, on=ITEM, how="semi")

    return (
        past.select(ITEM, *META, TIME)
        .group_by(ITEM)
        .agg(
            pl.struct(TIME, *META)
            .sort_by([TIME, *META], descending=[True, False, False, False], nulls_last=True)
            .first()
            .alias("last")
        )
        .unnest("last")
        .drop(TIME)
        .drop_nulls(MARKET)
    )
