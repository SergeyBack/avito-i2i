from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import polars as pl
from implicit.cpu.als import AlternatingLeastSquares
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from i2i.schema import DAY_US, ITEM, KEY, REQUEST, TIME, USER

from .candidates import MICRO
from .cross_region import coordinates, edges

X = pl.col
FEATURES = (
    "als_dot",
    "als_cos",
    "als_item_norm",
    "als_anchor_cos",
    "als_recent_cos",
    "als_history_max",
    "als_history_min",
    "als_history_mean",
    "als_last1_cos",
    "als_last2_cos",
    "als_last3_cos",
    "als_weighted_cos",
    "als_popularity",
)
COMPETITION = ("als_dot", "als_cos", "als_recent_cos", "als_history_max", "als_weighted_cos")


@dataclass(frozen=True)
class Factors:
    """Индексы покупателей и объявлений, их векторы ALS и размер аудитории объявлений."""

    users: np.ndarray
    items: np.ndarray
    uf: np.ndarray
    itf: np.ndarray
    audience: np.ndarray


def fit(past: pl.DataFrame) -> Factors:
    """Обучить 48-мерные факторы ALS на прошлом одной микрокатегории по всем регионам."""
    if past.filter(X(TIME) < 0)[MICRO].n_unique() != 1:
        raise ValueError("ALS fits one complete microcategory across all its regions")
    h = edges(past)
    u, i, r, c, _deg, audience, _decay, _raw, affinity = coordinates(h)

    conf = (1 + 8.0 * affinity).astype(np.float32)
    matrix = csr_matrix((conf, (r, c)), shape=(len(u), len(i)))
    model = AlternatingLeastSquares(
        factors=48,
        iterations=7,
        regularization=1.5,
        random_state=2026,
        num_threads=int(os.environ.get("OMP_NUM_THREADS", "1")),
    )
    with threadpool_limits(limits=1, user_api="blas"):
        model.fit(matrix, show_progress=False)
    return Factors(u, i, model.user_factors, model.item_factors, audience)


def unit(x):
    """Нормировать каждую строку по евклидовой норме, оставляя нулевые векторы нулевыми."""
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.divide(x, norm, out=np.zeros_like(x), where=norm > 0)


def locate(ids, keys):
    """Найти позиции ключей в отсортированном массиве ID и вернуть −1 для неизвестных ключей."""
    idx = np.searchsorted(ids, keys)
    safe = np.minimum(idx, len(ids) - 1)
    return np.where((idx < len(ids)) & (ids[safe] == keys), idx, -1)


def _rank(a, ids):
    """Вернуть ранги с единицы в исходном порядке кандидатов."""
    order = np.lexsort((ids, -a))
    out = np.empty(len(order), dtype=np.float32)
    out[order] = np.arange(1, len(order) + 1, dtype=np.float32)
    return out


def _metrics(model, nf, ui, pi, history, recent_weights, candidates):
    """Вычислить сходство кандидатов с покупателем, опорой и недавно просмотренными объявлениями."""
    cf = model.itf[candidates]
    cn = nf[candidates]
    fu = model.uf[ui]
    un = unit(fu[None, :])[0]
    dot = cf @ fu
    cos = cn @ un
    anchor_cos = cn @ nf[pi] if pi >= 0 else np.full(len(cn), np.nan, np.float32)
    empty = np.full(len(cn), np.nan, np.float32)
    if len(history):
        hist_vec = nf[history]
        sim = cn @ hist_vec.T
        weights = recent_weights / max(float(recent_weights.sum()), 1e-8)
        profile = unit((weights[:, None] * hist_vec).sum(axis=0, keepdims=True))[0]
        recent = cn @ profile
        maximum = sim.max(axis=1)
        minimum = sim.min(axis=1)
        mean = sim.mean(axis=1)
        last = [sim[:, k] if k < sim.shape[1] else empty for k in range(3)]
        weighted = sim @ weights
    else:
        recent = maximum = minimum = mean = weighted = empty
        last = [empty] * 3
    return np.column_stack(
        [
            dot,
            cos,
            np.linalg.norm(cf, axis=1),
            anchor_cos,
            recent,
            maximum,
            minimum,
            mean,
            *last,
            weighted,
            model.audience[candidates],
        ],
    ).astype(np.float32)


def enrich(pool, past, catalog, queries, prior, model, *, aux_count=150):
    """Добавить признаки ALS и относительные ранги без изменения исходных пар и их порядка.

    До aux_count дополнительных объявлений участвуют только в расчёте позиций и отставаний от лидера.
    """

    if aux_count < 0:
        raise ValueError("aux_count must be nonnegative")
    if len(model.users) == 0 or len(model.items) == 0:
        raise ValueError("empty ALS factors")
    if pool.select(KEY).n_unique() != len(pool):
        raise ValueError("duplicate candidate keys")
    cat = catalog.select(ITEM, "region_id")
    q = (
        queries.select(REQUEST, USER, "anchor_item_id")
        .join(cat, left_on="anchor_item_id", right_on=ITEM, how="inner", validate="m:1")
        .sort(REQUEST)
    )
    q_rows = {req: (buyer, anchor, region) for req, buyer, anchor, region in q.iter_rows()}
    regions = {values[0]: g[ITEM].sort().to_numpy() for values, g in cat.group_by("region_id")}
    scanned_users = q[USER].unique()
    clips = (
        past.filter(X(TIME) < 0)
        .join(scanned_users.to_frame(), on=USER, how="semi")
        .with_columns(
            kind=X("event_type").replace_strict(
                {"view": 0, "favorite": 1, "first_text_message": 2}, return_dtype=pl.UInt8
            )
        )
        .sort([USER, TIME, ITEM, "kind"], descending=[False, True, False, True])
        .filter(pl.int_range(pl.len()).over(USER) < 32)
        .group_by(USER, maintain_order=True)
        .agg(ITEM, TIME, "kind")
    )
    traces = {
        buyer: (np.array(items, np.int32), np.array(ts, np.int64), np.array(kind, np.uint8))
        for buyer, items, ts, kind in clips.iter_rows()
    }
    blocked = {
        b: set(ids)
        for b, ids in prior.join(scanned_users.to_frame(), on=USER, how="semi")
        .group_by(USER)
        .agg(ITEM)
        .iter_rows()
    }
    uf_norm = unit(model.itf)
    out = []
    derived = [f"{n}_{s}" for n in COMPETITION for s in ("rank", "gap")]
    schema = {
        REQUEST: pl.String,
        ITEM: pool.schema[ITEM],
        **{name: pl.Float32 for name in (*FEATURES, *derived)},
    }
    for req, original in pool.group_by(REQUEST, maintain_order=True):
        key = req[0]
        user, anchor, region = q_rows[key]
        ui = int(locate(model.users, np.array([user]))[0])
        if ui < 0:
            continue
        pi = int(locate(model.items, np.array([anchor]))[0])
        ori_items = original[ITEM].to_numpy()
        oi = locate(model.items, ori_items)
        keep = oi >= 0
        oi, orig_ids = oi[keep], ori_items[keep]
        if len(oi) == 0:
            continue
        trail = traces.get(
            user, (np.empty(0, np.int32), np.empty(0, np.int64), np.empty(0, np.uint8))
        )
        hi = locate(model.items, trail[0])
        hv = hi >= 0
        hi = hi[hv]
        w = ((1 + trail[2][hv] * 0.8) * np.exp2(trail[1][hv] / (3 * DAY_US))).astype(np.float32)
        auxiliary = np.empty(0, np.intp)
        if aux_count:
            legal_ids = regions[region]
            legal = locate(model.items, legal_ids)
            banned = (
                blocked.get(user, set())
                | set(ori_items.tolist())
                | {anchor}
                | set(trail[0].tolist())
            )
            okay = (legal >= 0) & ~np.isin(
                legal_ids, np.asarray(sorted(banned), dtype=legal_ids.dtype)
            )
            opts = legal[okay]
            if len(opts):
                values = np.empty(len(opts), np.float32)
                profile = (
                    unit((w[:, None] * uf_norm[hi]).sum(axis=0, keepdims=True))[0]
                    if len(hi)
                    else None
                )
                for a in range(0, len(opts), 8192):
                    ix = opts[a : a + 8192]
                    raw = model.itf[ix] @ model.uf[ui]
                    values[a : a + 8192] = (
                        raw if profile is None else raw + 0.35 * (uf_norm[ix] @ profile)
                    )
                take = np.lexsort((model.items[opts], -values))[:aux_count]
                auxiliary = opts[take]
        # Дополнительные конкуренты влияют на ранги. После расчёта оставляем исходные len(oi) строк.
        full = np.concatenate((oi, auxiliary))
        cf = _metrics(model, uf_norm, ui, pi, hi, w, full)
        rel = []
        for feature in COMPETITION:
            column = cf[:, FEATURES.index(feature)]
            if np.isfinite(column).any():
                rel.extend(
                    [
                        _rank(np.nan_to_num(column, nan=-np.inf), model.items[full]),
                        np.nanmax(column) - column,
                    ]
                )
            else:
                rel.extend([column, column])
        joined = np.column_stack((cf, *rel))[: len(oi)]
        for item, vals in zip(orig_ids, joined):
            out.append((key, int(item), *[float(v) if np.isfinite(v) else None for v in vals]))
    scores = pl.DataFrame(out, schema=schema, orient="row")
    merged = pool.join(scores, on=KEY, how="left", validate="1:1", maintain_order="left")
    if not merged.select(KEY).equals(pool.select(KEY)):
        raise RuntimeError("ALS changed source candidate keys or order")
    return merged
