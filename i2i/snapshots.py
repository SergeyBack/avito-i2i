from pathlib import Path

import polars as pl

from .validation import DAY_US, GROUP, META, TIME

EVENT = ["user_id", "item_id", "event_type", TIME]
REQUEST = ["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]


def source(data: Path, name: str, required: list[str]) -> pl.LazyFrame:
    table = pl.scan_parquet(data / f"{name}.parquet")
    missing = set(required) - set(table.collect_schema().names())
    if missing:
        raise ValueError(f"{name}: нет полей {sorted(missing)}")
    return table.select(required)


def read_requests(data: Path, extra: bool) -> pl.DataFrame:
    name = "requests_extra" if extra else "requests"
    requests = source(data, name, REQUEST).collect()
    if requests["request_id"].n_unique() != requests.height:
        raise ValueError(f"{name}: повтор request_id")
    if requests.filter(pl.col("anchor_view_offset_us") >= 0).height:
        raise ValueError(f"{name}: опорный просмотр за границей истории")
    return requests


def past_catalog(history: pl.LazyFrame) -> pl.DataFrame:
    past = history.filter(pl.col(TIME) < 0)
    latest = past.group_by("item_id").agg(pl.col(TIME).max()).collect(engine="streaming")
    matches = (
        past.select("item_id", TIME, *META)
        .join(latest.lazy(), on=["item_id", TIME], how="semi")
        .drop(TIME)
        .collect(engine="streaming")
    )
    return matches.sort(META, nulls_last=True).unique("item_id", keep="first")


def assign_batches(catalog: pl.DataFrame, weights: pl.DataFrame) -> pl.DataFrame:
    groups = (
        catalog.group_by(GROUP)
        .len(name="size")
        .join(weights, on=GROUP, how="left")
        .with_columns(weight=pl.col("len").fill_null(0) + pl.col("size"))
        .sort(["weight", *GROUP], descending=[True, False, False])
    )
    # Все объявления одной микрокатегории в регионе должны попасть в одну часть.
    loads = [0] * min(40, groups.height)
    batches = []
    for weight in groups["weight"]:
        index = loads.index(min(loads))
        loads[index] += weight
        batches.append(index)
    return groups.select(GROUP).with_columns(batch=pl.Series(batches, dtype=pl.Int32))


def prepare(data: Path, directory: Path, days: int) -> None:
    history = source(data, "history", [*EVENT, *META]).with_columns(pl.col(TIME) + days * DAY_US)
    past = history.filter(pl.col(TIME) < 0)
    if days:
        catalog = past_catalog(past)
    else:
        catalog = source(data, "catalog", ["item_id", *META]).collect()
    if catalog["item_id"].n_unique() != catalog.height:
        raise ValueError("В каталоге повторяются item_id")
    catalog = catalog.drop_nulls(GROUP)
    weights = past.group_by(GROUP).len().collect(engine="streaming")
    groups = assign_batches(catalog, weights)
    catalog = catalog.join(groups, on=GROUP)
    catalog.write_parquet(pl.PartitionBy(directory / "catalog", key="batch", include_key=False))
    end = DAY_US if days else 0
    events = (
        history.filter(pl.col(TIME) < end)
        .select(EVENT)
        .join(catalog.select("item_id", "batch").lazy(), on="item_id")
    )
    events.sink_parquet(
        pl.PartitionBy(directory / "events", key="batch", include_key=False),
        compression="lz4",
        mkdir=True,
        engine="streaming",
    )


def batches(directory: Path):
    for path in sorted((directory / "catalog").glob("batch=*")):
        catalog = pl.read_parquet(path)
        location = directory / "events" / path.name
        if location.exists():
            history = pl.read_parquet(location).join(catalog, on="item_id")
        else:
            history = pl.DataFrame(
                schema={
                    "user_id": pl.Int32,
                    "item_id": pl.Int32,
                    "event_type": pl.String,
                    TIME: pl.Int64,
                    **{key: pl.Int32 for key in META},
                }
            )
        yield history, catalog
