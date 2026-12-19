import numpy as np
import polars as pl

from .schema import ANCHOR, DAY_US, ITEM, KEY, MARKET, REQUEST, TIME, USER, c

H = DAY_US // 24
LOC = "location_id"
MSG = "first_text_message"
SEED = "seed"


def top(data, by, value, n):
    return data.sort([value, ITEM], descending=[True, False]).filter(
        pl.int_range(pl.len()).over(by) < n
    )


def transitions(history, source):
    ordered = history.sort([USER, *MARKET, TIME, ITEM, "event_type"])
    user = ordered.select(pl.struct([USER, *MARKET]).rle_id()).to_series().to_numpy()
    ts = ordered[TIME].to_numpy()
    item = ordered[ITEM].to_numpy()
    kind = (
        ordered["event_type"]
        .replace_strict({"view": 0, "favorite": 1, MSG: 2}, return_dtype=pl.Int8)
        .to_numpy()
    )
    pos = np.flatnonzero(np.isin(item, source[SEED].unique().to_numpy()))
    pieces = []
    # Учитываем соседние события только внутри истории одного покупателя на одном рынке.
    for k in range(-5, 6):
        if not k:
            continue
        a = pos[(pos + k >= 0) & (pos + k < len(item))]
        b = a + k
        ok = (user[a] == user[b]) & (item[a] != item[b]) & (np.abs(ts[a] - ts[b]) < H)
        a, b = a[ok], b[ok]
        pieces.append(
            pl.DataFrame(
                {
                    SEED: item[a],
                    ITEM: item[b],
                    "other": ordered[USER].to_numpy()[a],
                    "seconds": np.abs(ts[a] - ts[b]) / 1e6,
                    "distance": np.full(len(a), abs(k), dtype=np.int8),
                    "forward": ts[b] > ts[a],
                    "to_msg": kind[b] == 2,
                    "from_msg": kind[a] == 2,
                    "to_save": kind[b] == 1,
                    "age": -ts[b] / H,
                }
            )
        )
    pairs = (
        pl.concat(pieces)
        .group_by(SEED, ITEM, "other")
        .agg(
            c("seconds", "distance", "age").min(),
            c("forward", "to_msg", "from_msg", "to_save").any(),
        )
    )
    linked = (
        pairs.join(source, on=SEED)
        .filter(c("buyer") != c("other"))
        .with_columns(
            evidence=(
                (1 + 2 * c("to_msg") + c("to_save") + 2 * (c("from_msg") & c("prev_sent")))
                * (1 + 0.5 * c("forward"))
                * (1 + c("prev_sent") + c("prev_saved"))
                / (
                    (1 + c("distance"))
                    * (1 + c("seconds") / 180).sqrt()
                    * (1 + c("age") / 48).sqrt()
                    * (1 + c("seed_age") / 12).sqrt()
                )
            )
        )
    )
    return linked.group_by(KEY).agg(
        c("evidence").sum(),
        c("evidence").max().alias("strongest"),
        c("other").n_unique().alias("peers"),
        c(SEED).n_unique().alias("sources"),
        c("to_msg").sum().alias("next_msgs"),
        c("to_save").sum().alias("peer_saves"),
        c("forward").sum().alias("forward_n"),
        c("seconds").min().alias("min_delay"),
        (c("from_msg") & c("prev_sent")).sum().alias("shared_messages"),
        c("evidence").filter(c("prev_sent")).sum().alias("via_sent"),
    )


def generate(events, cat, old):
    queries = (
        old.select(REQUEST, ANCHOR, "buyer").unique().join(cat.rename({ITEM: ANCHOR}), on=ANCHOR)
    )
    catalog = cat.join(queries.select(MARKET).unique(), on=MARKET, how="semi")
    hist = events.filter(c(TIME) < 0)
    personal = (
        hist.join(queries.select("buyer").unique(), left_on=USER, right_on="buyer", how="semi")
        .join(catalog, on=ITEM)
        .join(
            queries.select(REQUEST, "buyer", ANCHOR, *MARKET).rename({"buyer": USER}),
            on=[USER, *MARKET],
        )
        .group_by(REQUEST, ITEM)
        .agg(
            (-c(TIME).max() / H).alias("seed_age"),
            (c("event_type") == MSG).any().alias("prev_sent"),
            (c("event_type") == "favorite").any().alias("prev_saved"),
            pl.len().alias("touches"),
        )
    )
    seeds = (
        personal.join(queries.select(REQUEST, "buyer", ANCHOR), on=REQUEST)
        .with_columns(
            priority=3 * (c(ITEM) == c(ANCHOR))
            + 1.5 * c("prev_sent")
            + c("prev_saved")
            + 1 / (1 + c("seed_age"))
        )
        .sort(["priority", "seed_age", ITEM], descending=[True, False, False])
        .filter(pl.int_range(pl.len()).over(REQUEST) < 12)
        .rename({ITEM: SEED})
    )
    recent = hist.filter(c(TIME) >= -7 * DAY_US).join(catalog, on=ITEM)
    graph = transitions(recent, seeds)
    stats = recent.group_by(ITEM).agg(
        (-c(TIME).min() / H).alias("first7"),
        (-c(TIME).max() / H).alias("last7"),
        c(USER).n_unique().alias("people7"),
        pl.len().alias("events7"),
        *[(c(TIME) >= -H * h).sum().alias(f"events_{h}") for h in [0.25, 1, 3, 12, 24]],
        *[
            ((c(TIME) >= -H * h) & (c("event_type") == MSG)).sum().alias(f"messages_{h}")
            for h in [1, 6, 24, 168]
        ],
        (c("event_type") == "favorite").sum().alias("saves7"),
    )
    items = catalog.join(stats, on=ITEM).with_columns(
        hot=(c("events_1") + 3 * c("messages_1") + c("events_0.25") * 2 + 0.2 * c("events_3"))
        / (c("events7") + 5).sqrt()
        / (1 + c("last7"))
    )
    places = [*MARKET, LOC]
    local = top(items, places, "hot", 60).join(queries, on=places).select(KEY)
    regional = (
        top(items, MARKET, "hot", 30).select(*MARKET, ITEM).join(queries, on=MARKET).select(KEY)
    )
    more = top(graph, REQUEST, "evidence", 120).select(KEY)
    own = personal.filter(~c("prev_sent")).with_columns(
        priority=1 / (1 + c("seed_age")) + c("prev_saved")
    )
    pool = (
        pl.concat(
            [old.select(KEY), top(own, REQUEST, "priority", 60).select(KEY), local, regional, more]
        )
        .unique()
        .join(queries.select(REQUEST, ANCHOR, *MARKET, c(LOC).alias("home")), on=REQUEST)
        .filter(c(ITEM) != c(ANCHOR))
        .join(catalog, on=[ITEM, *MARKET])
        .join(personal.filter(c("prev_sent")), on=KEY, how="anti")
        .join(personal, on=KEY, how="left")
        .join(graph, on=KEY, how="left")
        .join(items.drop(*MARKET, LOC), on=ITEM, how="left")
        .with_columns(
            (c(LOC) == c("home")).alias("near"), c("seed_age").is_not_null().alias("personal")
        )
        .drop(ANCHOR, *MARKET, LOC, "home", "prev_sent")
        .select(*KEY, pl.exclude(KEY).cast(pl.Float32).fill_null(0))
    )
    if pool.join(old, on=KEY, how="semi").height != old.height:
        raise ValueError("Lost original candidates")
    return pool


ORIG = [
    "user_views",
    "user_favorites",
    "user_age",
    "anchor_gap",
    "view_age",
    "recent_repeats",
    "span_sec",
    "returns_after_save",
    "sessions",
    "active_days",
    "repeat_day",
    "recency_rank",
    "co_users",
    "co_contacts",
    "co_similarity",
    "co_weight",
    "contacts_6h",
    "contacts_day",
    "views_day",
    "popularity",
    "last_contact_age",
    "first_age",
    "location_views",
    "location_contacts",
    "peer_contacts",
    "peer_score",
    "graph_score",
    "graph_rank",
    "affinity",
    "score",
    "same_location",
]


def assemble(p, old):
    old = old.select(KEY + ORIG).with_columns(incumbent=pl.lit(1.0, dtype=pl.Float32))
    p = p.join(old, on=KEY, how="left", maintain_order="left").fill_null(-1)
    if p["incumbent"].gt(0).sum() != old.height:
        raise ValueError("Потеряны исходные кандидаты при объединении")
    return p.with_columns(
        continuity=c("evidence") / (c("people7") + 5).sqrt(),
        fresh_strength=(c("events_1") + 1) / (c("events_24") + 12),
        first_contact=(c("messages_24") + 1) / (c("events_24") + 20),
        market_personal=c("personal").sum().over(REQUEST),
        pop_rank=c("hot").rank("min", descending=True).over(REQUEST).cast(pl.Float32),
        path_rank=c("evidence").rank("min", descending=True).over(REQUEST).cast(pl.Float32),
    )
