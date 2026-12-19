import numpy as np
import polars as pl

from .schema import ITEM, KEY, REQUEST, c


def features(pool: pl.DataFrame) -> pl.DataFrame:
    x = pl.col
    seen = x("user_views") + x("user_favorites") > 0
    return pool.drop(KEY).with_columns(
        ((x("contacts") + 1) / (x("views") + 50)).alias("contact_rate"),
        ((x("contacts_day") + 1) / (x("views_day") + 20)).alias("recent_rate"),
        ((x("favorites") + 1) / (x("views") + 20)).alias("favorite_rate"),
        ((x("views_day") + 1) / (x("views") + 10)).alias("trend"),
        (x("user_age") - x("age_anchor")).alias("relative_age"),
        seen.sum().over(pool["request_id"]).cast(pl.Float32).alias("seen_count"),
        x("user_favorites").sum().over(pool["request_id"]).alias("favorite_count"),
    )


RANK_COLS = ("score", "contacts_6h", "contacts_day", "peer_score", "co_similarity", "popularity")


def make_features(p: pl.DataFrame) -> pl.DataFrame:
    x = features(p)
    by = p["request_id"]
    ranks = [
        pl.col(k).rank("min", descending=True).over(by).cast(pl.Float32).alias(f"rank_{k}")
        for k in RANK_COLS
    ]
    g = pl.col("graph_score").clip(0).log1p()
    return x.with_columns(
        *ranks,
        graph_relative=(g / (g.max().over(by) + 1e-8)).cast(pl.Float32),
        reverse_graph_rank=pl.when(pl.col("graph_rank") > 0)
        .then(1 / (pl.col("graph_rank") + 2))
        .otherwise(0)
        .cast(pl.Float32),
        pop_log_recent=pl.col("contacts_6h").clip(0).log1p(),
        repeat_strength=pl.col("recent_repeats").clip(0).log1p(),
        seen=((pl.col("user_views") + pl.col("user_favorites")) > 0).cast(pl.Float32),
        contact_momentum=((pl.col("contacts_6h") + 0.5) / (pl.col("contacts_day") + 2)).cast(
            pl.Float32
        ),
    )


def score(frame, models):
    pool = frame.sort(KEY)
    requests = pool[REQUEST].to_numpy()
    starts = np.flatnonzero(np.r_[True, requests[1:] != requests[:-1]])
    sizes = np.diff(np.r_[starts, len(requests)])
    x = make_features(pool)
    base = 0.22 * (x["graph_relative"].to_numpy() * (1 - x["seen"].to_numpy()))
    for model, w in zip(models, (0.225, 0.525, 0.25)):
        raw = model.predict(
            x.select(model.feature_names_).to_numpy(order="fortran"),
            prediction_type="RawFormulaVal",
            thread_count=1,
        )
        # Оценки трёх моделей нормируем внутри каждого запроса перед смешиванием.
        raw -= np.repeat(np.add.reduceat(raw, starts) / sizes, sizes)
        std = np.sqrt(np.add.reduceat(raw * raw, starts) / sizes)
        base = base + w * raw / np.repeat(std.clip(0.1), sizes)
    rank = (
        pool.with_columns(base=pl.Series(base))
        .sort([REQUEST, "base", ITEM], descending=[False, True, False])
        .with_columns(pos=pl.int_range(pl.len()).over(REQUEST))
    )
    return rank.filter(c("pos") < 30)


def features_for_top(p):
    return p.with_columns(
        gap_anchor=c("age_anchor") - c("idle_all"),
        immediate=c("views_all_hour") - c("views_recent"),
        prev_fraction=(c("user_views") + 1) / (c("total_views") + 3),
        crowd=(c("events_1") + 1) / (c("events_24") + 12),
        peer_part=c("best_peer") / (c("peer_score") + 1),
        text_rate=(c("contacts_day") + 1) / (c("views_day") + 20),
        since_contact=c("sent_age") - c("user_age"),
        evidence_scaled=c("evidence") / (c("people7") + 5).sqrt(),
        rank_path=c("evidence").rank("min", descending=True).over(REQUEST),
        rank_pop=c("popularity").rank("min", descending=True).over(REQUEST),
        exposed=(c("user_views") > 0).sum().over(REQUEST),
        gap_top=c("base").max().over(REQUEST) - c("base"),
        gap_border=c("base") - c("base").get(9, null_on_oob=True).over(REQUEST),
        gap_prediction=c("pred").max().over(REQUEST) - c("pred"),
        gap_model=c("pred") - c("base"),
        seen_rate=(c("user_views") > 0).mean().over(REQUEST),
    )


def neural(x, model):
    mean, std, weights, bias, output = model
    logged = np.sign(x) * np.log1p(abs(x))
    normalized = np.clip((logged - mean) / std, -4, 4)
    hidden = np.tanh(normalized.reshape(-1, len(mean)) @ weights + bias)
    return (hidden @ output).reshape(x.shape[:2])


def rerank(frame, model, networks):
    features = features_for_top(frame).select(model.feature_names_).cast(pl.Float32)
    matrix = features.to_numpy(order="fortran")
    delta = model.predict(matrix, thread_count=1)
    # Отсутствующая десятая позиция даёт NaN. Для деревьев оставляем его, для сетей нужен ноль.
    for start in range(0, len(frame), 30000):
        inputs = np.nan_to_num(matrix[None, start : start + 30000, :], nan=0.0)
        correction = np.mean([neural(inputs, net) for net in networks], axis=0).ravel()
        block = delta[start : start + len(correction)]
        block[:] = 0.25 * block + 0.75 * correction
    return 1.35 * frame["base"].to_numpy() + delta


def top_ten(frame, values):
    if not np.isfinite(values).all():
        raise ValueError("Некорректные оценки объявлений")
    return (
        frame.select(KEY)
        .with_columns(value=pl.Series(values))
        .sort([REQUEST, "value", ITEM], descending=[False, True, False])
        .group_by(REQUEST)
        .agg(c(ITEM).head(10).cast(pl.String).str.join(" ").alias("item_ids"))
    )
