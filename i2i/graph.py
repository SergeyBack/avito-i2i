import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

HOUR = 3_600_000_000
GROUP = ["microcat_id", "region_id"]
PROFILE = ["user_id", *GROUP]
x = pl.col


def _trim(matrix, limit):
    """Оставить в каждой строке разреженной матрицы до limit сильнейших связей на месте."""
    matrix.eliminate_zeros()
    rows = np.flatnonzero(np.diff(matrix.indptr) > limit)
    for row in rows:
        a, b = matrix.indptr[row : row + 2]
        scores = matrix.data[a:b]
        cutoff = np.partition(scores, len(scores) - limit)[-limit]
        extra = limit - np.count_nonzero(scores > cutoff)
        ties = np.flatnonzero(scores == cutoff)
        scores[scores < cutoff] = 0
        if len(ties) > extra:
            ids = matrix.indices[a:b][ties]
            scores[ties[np.argsort(ids)[extra:]]] = 0
    matrix.eliminate_zeros()
    return matrix


def graph_pool(events, queries, personal):
    """Найти объявления через общие интересы покупателей в одной микрокатегории и регионе.

    Возвращает силу связи, оценку с поправкой на популярность и ранг для каждого кандидата.
    """
    schema = {
        "qid": queries.schema["qid"],
        "item_id": events.schema["item_id"],
        "affinity": pl.Float32,
        "graph_score": pl.Float32,
        "graph_rank": pl.Float32,
    }
    if events.is_empty() or personal.is_empty():
        return pl.DataFrame(schema=schema)
    edges = (
        events.group_by(*PROFILE, "item_id")
        .agg(x("ts").max(), x("kind").max(), pl.len().alias("visits"))
        .sort([*PROFILE, "ts", "item_id"], descending=[False] * 3 + [True, False])
        .with_columns(buyer=pl.struct(PROFILE).rle_id(), size=pl.len().over(PROFILE))
        .filter(pl.int_range(pl.len()).over(PROFILE) < 96)
        .with_columns(audience=pl.len().over("item_id"))
    )
    people = edges.unique("buyer").select(*PROFILE, "buyer").sort("buyer")
    index = queries.select("qid", *PROFILE).join(
        people, on=PROFILE, how="left", maintain_order="left"
    )
    own = index["buyer"].fill_null(people.height).to_numpy()
    items, cols = np.unique(edges["item_id"].to_numpy(), return_inverse=True)
    rows = edges["buyer"].to_numpy()
    n_people = people.height
    shape = n_people, len(items)
    audience = np.bincount(cols, minlength=len(items))
    age = -edges["ts"].to_numpy() / HOUR
    kind = edges["kind"].to_numpy()
    visits = edges["visits"].to_numpy()
    strength = 1.0 + 0.3 * np.log(visits) + 0.55 * (kind == 1) + 1.1 * (kind == 2)
    recent = 0.25 + 0.75 / (1 + age / 72)
    focus = np.power(6.0 + edges["size"].to_numpy(), -0.46)
    links = strength * focus * (0.5 + 0.5 * recent) / np.power(4 + audience[cols], 0.42)
    inverted = csr_matrix((links, (cols, rows)), shape=shape[::-1])
    output = strength * recent * (1 + 0.9 * (kind == 2))
    choices = csr_matrix((output, (rows, cols)), shape=shape)
    seeds = (
        personal.join(queries.select("qid", "anchor_item_id"), on="qid")
        .with_columns(
            w=(
                (
                    1
                    + 1.6 * (x("item_id") == x("anchor_item_id"))
                    + 0.65 * (x("user_favorites") > 0)
                    + 0.65 * x("contacted")
                    + 0.25 * x("user_views").log1p()
                )
                / (1 + x("user_age") / 36).sqrt()
            )
        )
        .sort(["qid", "w", "item_id"], descending=[False, True, False])
        .filter(pl.int_range(pl.len()).over("qid") < 36)
    )
    pos = np.searchsorted(items, seeds["item_id"].to_numpy())
    valid = (pos < len(items)) & (items[pos.clip(0, len(items) - 1)] == seeds["item_id"].to_numpy())
    profiles = csr_matrix(
        (seeds["w"].to_numpy()[valid], (seeds["qid"].to_numpy()[valid], pos[valid])),
        shape=(queries.height, len(items)),
    )
    penalty = np.power(5 + audience, -0.33)
    pieces = []
    block = min(384, max(1, 3_000_000 // max(1, n_people, len(items))))
    for start in range(0, len(queries), block):
        end = min(start + block, len(queries))
        # Два перехода по графу дают соседей, затем их объявления. Собственный голос исключаем.
        match = profiles[start:end] @ inverted
        user_rows = np.repeat(own[start:end], np.diff(match.indptr))
        match.data[match.indices == user_rows] = 0
        match = _trim(match, 180)
        match.data **= 1.65
        pred = match @ choices
        pred.data *= penalty[pred.indices]
        pred = _trim(pred, 150)
        coo = pred.tocoo()
        pieces.append(
            pl.DataFrame(
                {
                    "qid": (coo.row + start).astype(np.uint32),
                    "item_id": items[coo.col],
                    "affinity": (coo.data / penalty[coo.col]).astype(np.float32),
                    "graph_score": coo.data.astype(np.float32),
                }
            )
        )
    return (
        pl.concat(pieces)
        .sort(["qid", "graph_score", "item_id"], descending=[False, True, False])
        .with_columns(graph_rank=pl.int_range(1, pl.len() + 1).over("qid").cast(pl.Float32))
    )
