import polars as pl

from i2i.schema import DAY_US, ITEM, KEY, REQUEST, TIME, USER, c
from i2i.validation import metrics

from .candidates import MICRO
from .dataset import MSG, labels, latest_catalog, mature_queries, sequences
from .pipeline import features, rank
from .protocol import compact, save_json, sha


def split(events, day, contacts):
    """Разделить события относительно начала суток T−day и построить допустимые цели.

    Время в возвращаемой истории отсчитывается от границы среза в микросекундах.
    """
    cutoff = -day * DAY_US
    past = events.filter(c(TIME) < cutoff).with_columns(c(TIME) - cutoff)
    future = events.filter(c(TIME).is_between(cutoff, cutoff + DAY_US, closed="left")).with_columns(
        c(TIME) - cutoff
    )
    catalog = latest_catalog(past.lazy()).collect(engine="streaming")
    # Первое сообщение на самой границе уже может быть целью. Оно ещё не блокирует объявление.
    prior = contacts.filter(c(TIME) < cutoff).select(USER, ITEM)
    anchors = mature_queries(past, catalog)
    truth = labels(future, catalog, anchors, prior)
    queries = anchors.join(truth, on=REQUEST, how="semi")
    prior = prior.join(queries, on=USER, how="semi")
    return past, catalog, queries, prior, truth


def folds(data, days):
    """По очереди подготовить полные списки, последовательности и цели для каждой категории и даты."""
    raw = pl.scan_parquet(data / "history.parquet")
    contacts = (
        raw.filter(c("event_type") == MSG)
        .group_by(USER, ITEM)
        .agg(c(TIME).min())
        .collect(engine="streaming")
    )
    categories = raw.select(MICRO).unique().sort(MICRO).collect(engine="streaming")
    for cat in categories[MICRO]:
        events = raw.filter(c(MICRO) == cat).collect(engine="streaming")
        for day in days:
            past, catalog, queries, prior, truth = split(events, day, contacts)
            if queries.is_empty():
                continue
            pool = features(past, catalog, queries, prior)
            seq = sequences(past, catalog, queries)
            print(f"T−{day} | {cat} | {len(queries)} запросов", flush=True)
            yield cat, day, pool, seq, truth


def build(data, root, days):
    """Записать обучающие пары по категориям и сохранить контрольные суммы файлов каждого дня."""
    parts = {d: [] for d in days}
    for cat, day, pool, seq, truth in folds(data, days):
        directory = root / f"d{day}"
        directory.mkdir(parents=True, exist_ok=True)
        if pool[REQUEST].n_unique() != len(seq):
            raise ValueError("Пустая группа в обучающем срезе")
        path = directory / f"pool-{cat}.parquet"
        compact(path, pool)
        parts[day].append((path, seq, truth))
    for day, pieces in parts.items():
        if not pieces:
            raise ValueError(f"Нет обучающих запросов на T−{day}")
        directory = root / f"d{day}"
        paths, sequences_by_cat, targets = zip(*pieces)
        seq = pl.concat(sequences_by_cat).sort(REQUEST)
        truth = pl.concat(targets).sort(KEY)
        if seq[REQUEST].n_unique() != len(seq) or truth.select(KEY).n_unique() != len(truth):
            raise ValueError("Повтор запроса или цели между микрокатегориями")
        compact(directory / "sequence.parquet", seq)
        compact(directory / "truth.parquet", truth)
        files = [*paths, directory / "sequence.parquet", directory / "truth.parquet"]
        save_json(
            directory / "manifest.json",
            {"day": day, "queries": len(seq), "hashes": {f.name: sha(f) for f in files}},
        )


def evaluate(data, models):
    """Сравнить порядок RRF и результат SetChoice на одних и тех же целях T−1."""
    truth, sources, ranked = [], [], []
    for _, _, pool, seq, targets in folds(data, [1]):
        truth.append(targets)
        if pool.is_empty():
            continue
        # Recall генератора измеряем до перестановки. Сети передаём весь список, включая позиции за сотой.
        initial = pool.sort([REQUEST, "source_rrf", ITEM], descending=[False, True, False])
        sources.append(initial.select(KEY).group_by(REQUEST).head(100))
        ranked.append(rank(pool, seq, models).select(KEY).group_by(REQUEST).head(100))
    if not truth:
        raise ValueError("Нет целевых запросов на T−1")
    labels_all = pl.concat(truth)
    empty = labels_all.clear()
    ordered = pl.concat(ranked) if ranked else empty
    candidates = pl.concat(sources) if sources else empty
    result = metrics(labels_all, ordered)
    return {
        "requests": result["requests"],
        "targets": len(labels_all),
        "ndcg@10": result["ndcg@10"],
        "candidate_recall@100": metrics(labels_all, candidates)["recall@100"],
        "ranked_recall@100": result["recall@100"],
        "ranked_recall@10": result["recall@10"],
    }
