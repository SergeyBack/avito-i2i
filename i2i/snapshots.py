from pathlib import Path

import polars as pl

REQUEST = ["request_id", "user_id", "anchor_item_id", "anchor_view_offset_us"]


def source(data: Path, name: str, required: list[str]) -> pl.LazyFrame:
    """Проверить схему Parquet и вернуть ленивую выборку обязательных полей."""
    table = pl.scan_parquet(data / f"{name}.parquet")
    missing = set(required) - set(table.collect_schema().names())
    if missing:
        raise ValueError(f"{name}: нет полей {sorted(missing)}")
    return table.select(required)


def read_requests(data: Path, extra: bool) -> pl.DataFrame:
    """Загрузить запросы и отклонить дубли ID и опорные просмотры за границей истории."""
    name = "requests_extra" if extra else "requests"
    requests = source(data, name, REQUEST).collect()
    if requests["request_id"].n_unique() != requests.height:
        raise ValueError(f"{name}: повтор request_id")
    if requests.filter(pl.col("anchor_view_offset_us") >= 0).height:
        raise ValueError(f"{name}: опорный просмотр за границей истории")
    return requests
