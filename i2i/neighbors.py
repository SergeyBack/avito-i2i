import polars as pl

GROUP = ["microcat_id", "region_id"]
HOUR = 3_600_000_000
x = pl.col


def similar_buyers(events: pl.DataFrame, queries: pl.DataFrame, personal: pl.DataFrame):
    """Найти покупателей с общими интересами и собрать их голоса за объявления региона."""
    interests = (
        personal.join(queries.select("qid", "user_id", "anchor_item_id"), on="qid")
        .with_columns(
            weight=(
                10
                + 16 * (x("item_id") == x("anchor_item_id")).cast(pl.Int32)
                + 5 * (x("user_favorites") > 0)
                + 4 * x("contacted")
                + 6 * (x("user_age") < 24)
                + 3 * (x("user_views") > 1)
            )
        )
        .sort(["qid", "weight", "user_age", "item_id"], descending=[False, True, False, False])
        .filter(pl.int_range(pl.len()).over("qid") < 10)
        .select("qid", "user_id", "item_id", "weight")
    )
    visits = (
        events.join(interests.select("item_id"), on="item_id", how="semi")
        .group_by("item_id", "user_id")
        .agg(x("ts").max(), x("kind").max())
        .sort(["item_id", "ts", "user_id"], descending=[False, True, False])
        .with_columns(audience=pl.len().over("item_id"))
        .filter(pl.int_range(pl.len()).over("item_id") < 160)
        .rename({"user_id": "peer"})
    )
    peers = (
        interests.join(visits, on="item_id")
        .filter(x("user_id") != x("peer"))
        .with_columns(
            vote=(
                x("weight")
                * (10 + x("kind").cast(pl.Int32) * 2 + 5 * (x("ts") >= -48 * HOUR))
                / (10 + x("audience")).sqrt()
            )
            .round()
            .cast(pl.Int32)
        )
        .group_by("qid", "peer")
        .agg(x("vote").sum(), pl.len().alias("shared"), x("ts").max().alias("reference"))
        .sort(["qid", "vote", "reference", "peer"], descending=[False, True, True, False])
        .filter(pl.int_range(pl.len()).over("qid") < 35)
        .join(queries.select("qid", *GROUP), on="qid")
    )
    peer_key = ["peer", *GROUP]
    choices = (
        events.rename({"user_id": "peer"})
        .join(peers.select(peer_key), on=peer_key, how="semi")
        .group_by(*peer_key, "item_id")
        .agg(x("ts").max(), x("kind").max())
        .sort(["ts", "item_id"], descending=[True, False])
        .filter(pl.int_range(pl.len()).over(peer_key) < 40)
    )
    return (
        peers.join(choices, on=peer_key)
        .with_columns(
            points=(
                x("vote")
                * (1 + x("kind").cast(pl.Int32) ** 2)
                * (1 + (x("ts") >= -48 * HOUR).cast(pl.Int32))
                * (1 + ((x("ts") - x("reference")).abs() <= HOUR).cast(pl.Int32))
            )
        )
        .group_by("qid", "item_id")
        .agg(
            pl.len().alias("peer_count"),
            (x("kind") == 2).sum().alias("peer_contacts"),
            x("shared").max().alias("max_shared"),
            x("points").max().alias("best_peer"),
            x("points").sum().alias("peer_score"),
        )
        .sort(["peer_score", "item_id"], descending=[True, False])
        .filter(pl.int_range(pl.len()).over("qid") < 90)
    )
