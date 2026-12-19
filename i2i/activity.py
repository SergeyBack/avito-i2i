import polars as pl

from .schema import ANCHOR, DAY_US, ITEM, KEY, TIME, USER, c

H = DAY_US // 24
MSG = "first_text_message"


def timeline(rows):
    view = c("event_type") == "view"
    msg = c("event_type") == MSG
    fav = c("event_type") == "favorite"
    ordered = (
        rows.filter(c(TIME) < 0)
        .sort([USER, TIME, ITEM, "event_type"])
        .with_columns(
            dt=(c(TIME).shift(-1).over(USER) - c(TIME)) / 1e6,
            gap=(c(TIME) - c(TIME).shift(1).over(USER)) / 1e6,
            newer=(c(TIME).max().over(USER) - c(TIME)) / 1e6,
            next_kind=c("event_type").shift(-1).over(USER),
            after_item=c(ITEM).shift(-1).over(USER),
            rn=pl.int_range(pl.len()).over(USER),
            session=(c(TIME).diff().over(USER) > H // 2).fill_null(False).cast(pl.Int32),
        )
        .with_columns(session=c("session").cum_sum().over(USER))
        .with_columns(
            new_session=c("session").max().over(USER) - c("session"),
            next_same=c(ITEM) == c("after_item"),
            next_msg=(c("next_kind") == MSG) & (c("dt") <= 300),
            trailing=c("rn").max().over(USER) - c("rn"),
        )
    )
    profile = ordered.group_by(USER).agg(
        (-c(TIME).max() / H).alias("idle_all"),
        (view & (c(TIME) > -H)).sum().alias("views_all_hour"),
        (msg & (c(TIME) > -H)).sum().alias("messages_all_hour"),
        msg.sum().alias("messages_all"),
        view.sum().alias("views_all"),
        (msg & (c("new_session") == 0)).sum().alias("sess_msg_all"),
        (-c(TIME).filter(msg).max() / H).alias("last_msg_all"),
        c("dt").filter(view & (c("dt") <= 300)).median().alias("typical_dwell"),
        c("dt").filter(view & c("next_msg") & c("next_same")).median().alias("typical_msg_dwell"),
        c("dt").filter(view & (c("dt") <= 300)).quantile(0.8).alias("long_dwell"),
    )
    details = ordered.group_by(USER, ITEM).agg(
        c("dt").filter(view).last().alias("exit_sec"),
        c("gap").filter(view).last().alias("entry_sec"),
        c("dt").filter(view & (c("dt") <= 300)).max().alias("max_dwell"),
        c("dt").filter(view & (c("dt") <= 300)).sum().alias("sum_dwell"),
        (view & (c("dt") < 4)).sum().alias("skips"),
        c("session").n_unique().alias("visits_all"),
        c("new_session").min().alias("session_dist"),
        c("trailing").min().alias("events_since"),
        c("newer").min().alias("elapsed_since"),
        c("next_msg").last().alias("before_msg"),
        (view & c("next_same") & (c("next_kind") == "favorite")).any().alias("saved_direct"),
        (fav & (c("trailing") == 0)).any().alias("last_fav"),
        (view & (c("new_session") == 0)).sum().alias("views_last_session"),
        (view & (c(TIME) > -H)).sum().alias("views_recent"),
    )
    return profile, details


def enrich(old, rows):
    profile, details = timeline(rows)
    p = (
        old.rename({"buyer": USER})
        .join(profile, on=USER)
        .join(details, on=[USER, ITEM], how="left")
        .join(
            details.select(
                USER,
                c(ITEM).alias(ANCHOR),
                c("events_since").alias("since_anchor"),
                c("entry_sec").alias("anchor_entry"),
            ),
            on=[USER, ANCHOR],
            how="left",
        )
        .with_columns(
            dwell_lift=(c("exit_sec").clip(0, 300) + 1) / (c("typical_dwell") + 1),
            dwell_msg_diff=(c("exit_sec") - c("typical_msg_dwell")).abs(),
            since_diff=c("events_since").cast(pl.Float64) - c("since_anchor"),
        )
        .drop(USER, ANCHOR)
        .select(*KEY, pl.exclude(KEY).cast(pl.Float32).fill_null(-1))
        .sort(KEY)
    )
    if p.height != old.height:
        raise ValueError("Нарушена полнота признаков активности")
    return p
