from collections import defaultdict
from math import fsum, log2

import polars as pl

DAY_US = 86_400_000_000
TIME = "event_time_offset_us"
META = ["microcat_id", "location_id", "region_id"]
GROUP = ["microcat_id", "region_id"]
USER_GROUP = ["user_id", *GROUP]
PAIR = ["user_id", "item_id"]
MESSAGE = "first_text_message"


def make_split(
    history: pl.DataFrame, catalog: pl.DataFrame | None = None
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    past = history.filter(pl.col(TIME) < 0)
    if catalog is None:
        catalog = (
            past.select("item_id", *META, TIME)
            .sort([TIME, *META], descending=[True, False, False, False])
            .unique("item_id", keep="first")
            .drop(TIME)
        )
    anchors = (
        past.filter((pl.col("event_type") == "view") & (pl.col(TIME) >= -DAY_US // 4))
        .select(*PAIR, TIME)
        .join(catalog, on="item_id")
        .sort([TIME, "item_id"], descending=[True, False])
        .unique(USER_GROUP, keep="first")
        .rename({"item_id": "anchor_item_id", TIME: "anchor_view_offset_us"})
        .with_columns(request_id=pl.format("r_{}_{}", "user_id", "anchor_item_id"))
    )
    previous = past.filter(pl.col("event_type") == MESSAGE).select(PAIR)
    labels = (
        history.filter(
            (pl.col("event_type") == MESSAGE) & pl.col(TIME).is_between(0, DAY_US, closed="left")
        )
        .select(PAIR)
        .unique()
        .join(previous, on=PAIR, how="anti")
        .join(catalog, on="item_id")
        .join(anchors.select(*USER_GROUP, "request_id", "anchor_item_id"), on=USER_GROUP)
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .select("request_id", "item_id")
        .sort("request_id", "item_id")
    )
    requests = (
        anchors.join(labels, on="request_id", how="semi")
        .select("request_id", "user_id", "anchor_item_id", "anchor_view_offset_us")
        .sort("request_id")
    )
    return catalog, requests, labels


def metrics(labels: pl.DataFrame, ranking: pl.DataFrame) -> dict[str, float | int]:
    relevant = defaultdict(set)
    for req, item in labels.select("request_id", "item_id").iter_rows():
        relevant[req].add(item)
    top = ranking.group_by("request_id").agg(pl.col("item_id").head(100))
    discount = [1 / log2(i + 2) for i in range(10)]
    ndcg, recall = [], []
    for req, items in top.iter_rows():
        if req not in relevant:
            continue
        if len(set(items)) != len(items):
            raise ValueError(f"Повтор объявления в выдаче {req}")
        targets = relevant[req]
        dcg = fsum(weight for item, weight in zip(items, discount) if item in targets)
        # В знаменатель входят и цели, которых не было среди кандидатов.
        ndcg.append(dcg / fsum(discount[: len(targets)]))
        recall.append(len(targets.intersection(items)) / len(targets))

    total = len(relevant)
    return {
        "ndcg@10": fsum(ndcg) / total if total else 0.0,
        "recall@100": fsum(recall) / total if total else 0.0,
        "requests": total,
    }
