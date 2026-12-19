import polars as pl

HOUR = 3_600_000_000
x = pl.col


def timeline(events, queries):
    keys = ["user_id", "microcat_id", "region_id"]
    pair = ["qid", "item_id"]
    view = x("kind") == 0
    saved = x("kind") == 1
    sent = x("kind") == 2
    recent = x("ts") >= -6 * HOUR
    rows = (
        events.join(queries.select(*keys, "qid", "anchor_item_id"), on=keys)
        .sort("qid", "ts", "item_id", "kind")
        .with_columns(
            previous=x("ts").shift(1).over("qid"),
            next_action=x("kind").shift(-1).over("qid"),
            previous_item=x("item_id").shift(1).over("qid"),
            first_save=x("ts").filter(saved).min().over(pair),
            last_message=x("ts").filter(sent).max().over("qid"),
        )
        .with_columns(
            session=((x("ts") - x("previous")) > HOUR // 2)
            .fill_null(False)
            .cast(pl.UInt32)
            .cum_sum()
            .over("qid"),
            returned=(x("ts") > x("first_save")) & view,
        )
        .with_columns(last_session=x("session").max().over("qid"))
    )
    profile = rows.group_by("qid").agg(
        view.sum().alias("total_views"),
        sent.sum().alias("total_messages"),
        (view & recent).sum().alias("session_views"),
        (sent & recent).sum().alias("session_messages"),
        (saved & recent).sum().alias("session_saves"),
        (x("returned") & recent).sum().alias("session_returns"),
        (sent & x("first_save").is_not_null()).sum().alias("messages_on_saved"),
        (sent & (x("item_id") == x("anchor_item_id"))).any().alias("sent_anchor"),
        (saved & (x("item_id") == x("anchor_item_id"))).any().alias("saved_anchor"),
        ((x("ts") - x("previous")).filter(sent) / 1e6).median().alias("message_delay"),
        x("item_id")
        .filter(x("session") == x("last_session"))
        .n_unique()
        .alias("last_session_size"),
    )
    details = (
        rows.group_by(pair)
        .agg(
            x("session").n_unique().alias("sessions"),
            (x("session") == x("last_session")).any().alias("in_last_session"),
            x("returned").sum().alias("returns_after_save"),
            (view & recent).sum().alias("recent_repeats"),
            ((x("ts").max() - x("ts").min()) / 1e6).alias("span_sec"),
            ((x("ts").max() - x("last_message").max()) / 1e6).alias("since_message_sec"),
            ((x("ts").max() - x("first_save").min()) / 1e6).alias("since_save_sec"),
            ((x("ts") - x("previous")).filter(view).last() / 1e6).alias("prev_gap_sec"),
            (view & (x("previous_item") == x("item_id"))).sum().alias("immediate_repeat"),
            (x("next_action").last() == 2).alias("followed_by_message"),
            x("ts").filter(saved).max().alias("last_saved"),
            x("ts").max().alias("latest"),
        )
        .with_columns(
            x("last_saved").rank("min", descending=True).over("qid").alias("favorite_rank"),
            (
                (x("latest") - x("latest").shift(1))
                .abs()
                .over("qid", order_by=["latest", "item_id"])
                / 1e6
            ).alias("gap_in_list"),
        )
        .drop("latest", "last_saved")
    )
    return profile, details


def add_timeline(pool, profile, details):
    return (
        pool.join(profile, on="qid", how="left", maintain_order="left")
        .join(details, on=["qid", "item_id"], how="left", maintain_order="left")
        .with_columns(pl.exclude(pool.columns).cast(pl.Float32).fill_null(-1))
    )
