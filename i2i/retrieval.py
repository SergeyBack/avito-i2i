import numpy as np
import polars as pl

GROUP = ["microcat_id", "region_id"]
PAIR = ["anchor_item_id", "item_id"]
KEY = ["qid", "item_id"]
HOUR = 3_600_000_000
VIEW, FAVORITE, MESSAGE = 0, 1, 2
LIMIT = 100
col = pl.col


def _top(frame, keys, score, limit):
    """Взять первые limit объявлений по оценке внутри каждой группы."""
    ordered = frame.sort([score, "item_id"], descending=[True, False])
    return ordered.filter(pl.int_range(pl.len()).over(keys) < limit)


def _personal(events, queries):
    """Собрать частоты, давность действий и признак прошлого контакта для каждой пары запроса и объявления."""
    return (
        events.join(queries.select("qid", "user_id", *GROUP, "anchor_us"), on=["user_id", *GROUP])
        .sort(["qid", "ts", "item_id", "kind"])
        .with_columns(
            gap=(col("ts").shift(-1).over("qid") - col("ts")) / 1_000_000,
            age=-col("ts") / HOUR,
        )
        .group_by(KEY)
        .agg(
            (col("kind") == MESSAGE).any().alias("contacted"),
            (col("kind") == VIEW).sum().alias("user_views"),
            (col("kind") == FAVORITE).sum().alias("user_favorites"),
            (-col("ts").max() / HOUR).alias("user_age"),
            ((col("ts") - col("anchor_us")).abs().min() / HOUR).alias("anchor_gap"),
            (col("ts") > col("anchor_us")).any().alias("after_anchor"),
            col("age").max().alias("first_user_age"),
            col("age").filter(col("kind") == FAVORITE).min().alias("favorite_age"),
            col("age").filter(col("kind") == VIEW).min().alias("view_age"),
            col("gap").filter(col("kind") == VIEW).last().clip(0, 600).alias("last_gap_sec"),
            col("gap").filter(col("kind") == VIEW).clip(0, 600).sum().alias("total_gap_sec"),
            ((col("age") <= 24) & (col("kind") == VIEW)).sum().alias("repeat_day"),
            (col("age") // 24).n_unique().alias("active_days"),
        )
        .with_columns(
            col("user_age").rank("min").over("qid").alias("recency_rank"),
            col("contacted").sum().over("qid").alias("sent_count"),
            col("user_age").filter(col("contacted")).min().over("qid").alias("sent_age"),
            col("user_age")
            .filter(col("user_favorites") > 0)
            .min()
            .over("qid")
            .alias("latest_saved_age"),
        )
    )


def _popularity(events, catalog):
    """Оценить спрос по просмотрам, сохранениям и контактам за несколько временных окон."""
    view = col("kind") == VIEW
    favorite = col("kind") == FAVORITE
    contact = col("kind") == MESSAGE
    today = col("ts") >= -24 * HOUR
    stats = events.group_by("item_id").agg(
        view.sum().alias("views"),
        col("user_id").n_unique().alias("audience"),
        (contact & (col("ts") >= -6 * HOUR)).sum().alias("contacts_6h"),
        (-col("ts").filter(contact).max() / HOUR).alias("last_contact_age"),
        (-col("ts").filter(favorite).max() / HOUR).alias("last_save_age"),
        (view & (col("ts") >= -HOUR)).sum().alias("views_hour"),
        (contact & (col("ts") >= -168 * HOUR)).sum().alias("contacts_week"),
        (view & (col("ts") >= -168 * HOUR)).sum().alias("views_week"),
        favorite.sum().alias("favorites"),
        contact.sum().alias("contacts"),
        (view & today).sum().alias("views_day"),
        (favorite & today).sum().alias("favorites_day"),
        (contact & today).sum().alias("contacts_day"),
        (view & (col("ts") >= -6 * HOUR)).sum().alias("views_6h"),
        (-col("ts").min() / HOUR).alias("first_age"),
        (-col("ts").max() / HOUR).alias("last_age"),
    )
    activity = (
        0.04 * col("views")
        + 0.3 * col("favorites")
        + 1.5 * col("contacts")
        + col("views_day")
        + 3 * col("favorites_day")
        + 12 * col("contacts_day")
        + 2 * col("views_6h")
    )
    return (
        catalog.select("item_id", *GROUP, "location_id")
        .join(stats, on="item_id", how="left")
        .with_columns(pl.exclude("item_id", *GROUP, "location_id").fill_null(0))
        .with_columns(activity.log1p().alias("popularity"))
    )


def _pair_counts(events, anchors):
    """Посчитать соседние действия в пределах часа и шести позиций от последнего просмотра опоры."""
    ordered = events.sort(["user_id", *GROUP, "ts", "item_id", "kind"]).rechunk()
    positions = (
        ordered.with_row_index("pos")
        .filter(col("kind") == VIEW)
        .join(anchors, left_on="item_id", right_on="anchor_item_id", how="semi")
        .group_by("item_id", "user_id")
        .agg(col("pos").max())
        .get_column("pos")
        .to_numpy()
        .astype(np.int64)
    )
    user, category, region, ts, item, kind = (
        ordered[name].to_numpy() for name in ["user_id", *GROUP, "ts", "item_id", "kind"]
    )
    offsets = np.array([*range(-6, 0), *range(1, 7)])
    chunks = []
    # Для каждого покупателя оставляем последний просмотр опоры и ограничиваем размер временных массивов.
    for start in range(0, len(positions), 80_000):
        pos = positions[start : start + 80_000]
        left = np.repeat(pos, len(offsets))
        right = (pos[:, None] + offsets).ravel()
        valid = (right >= 0) & (right < len(ordered))
        left, right = left[valid], right[valid]
        valid = (
            (user[left] == user[right])
            & (category[left] == category[right])
            & (region[left] == region[right])
            & (item[left] != item[right])
            & (np.abs(ts[left] - ts[right]) <= HOUR)
        )
        left, right = left[valid], right[valid]
        edges = pl.DataFrame(
            {
                "pos": left,
                "anchor_item_id": item[left],
                "item_id": item[right],
                "co_recent": ts[left] >= -48 * HOUR,
                "co_contacts": kind[right] == MESSAGE,
                "co_weight": 7 - np.abs(left - right) + 2 * kind[right],
            }
        )
        distinct = edges.group_by("pos", *PAIR).agg(
            col("co_recent").max(), col("co_contacts").max(), col("co_weight").max()
        )
        chunks.append(
            distinct.group_by(PAIR).agg(
                pl.len().alias("co_users"),
                col("co_recent").sum(),
                col("co_contacts").sum(),
                col("co_weight").sum(),
            )
        )
    if not chunks:
        return pl.DataFrame(
            schema={
                "anchor_item_id": events.schema["item_id"],
                "item_id": events.schema["item_id"],
                "co_users": pl.UInt32,
                "co_recent": pl.UInt32,
                "co_contacts": pl.UInt32,
                "co_weight": pl.Int64,
            }
        )
    return pl.concat(chunks).group_by(PAIR).sum()


def _neighbors(events, queries, items):
    """Упорядочить соседей опоры по совместным действиям с поправкой на число просмотров."""
    anchors = queries.select("anchor_item_id").unique()
    counts = _pair_counts(events, anchors)
    weight = col("co_weight") + 5.0 * col("co_recent") + 12.0 * col("co_contacts")
    pairs = counts.join(items.select("item_id", "views"), on="item_id").with_columns(
        (weight / (10 + col("views")).sqrt()).alias("co_similarity")
    )
    return _top(pairs.drop("views"), "anchor_item_id", "co_similarity", LIMIT)


def _popular_pool(items, queries, personal):
    """Объединить популярные варианты по локации и региону с запасом на исключения."""
    local = [*GROUP, "location_id"]
    nearby = _top(items.select(*local, "item_id", "popularity"), local, "popularity", 70)
    local_pool = queries.join(nearby, on=local).select(KEY)
    # Запас на исключение опоры и объявлений, по которым покупатель уже писал.
    blocked = personal.filter(col("contacted")).group_by("qid").len()
    sizes = queries.select("qid", *GROUP).join(blocked, on="qid", how="left").fill_null(0)
    ordered = (
        items.select(*GROUP, "item_id", "popularity")
        .sort(["popularity", "item_id"], descending=[True, False])
        .with_columns(pl.int_range(pl.len()).over(GROUP).alias("rank"))
    )
    global_pool = []
    for batch in sizes.with_columns((col("len") // LIMIT).alias("bucket")).partition_by("bucket"):
        depth = LIMIT + 1 + batch["len"].max()
        popular = ordered.filter(col("rank") < depth)
        global_pool.append(
            batch.join(popular, on=GROUP).filter(col("rank") < LIMIT + 1 + col("len")).select(KEY)
        )
    return pl.concat([local_pool, *global_pool])
