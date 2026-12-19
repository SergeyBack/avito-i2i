from __future__ import annotations

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from i2i.schema import ANCHOR, DAY_US, ITEM, REQUEST, TIME, USER

MSG = "first_text_message"
DETAILS = (
    "cross_support",
    "cross_best_peer",
    "cross_recent",
    "cross_contacts",
    "cross_favorites",
    "cross_peer_strength",
    "cross_audience",
)


def edges(past: pl.DataFrame) -> pl.DataFrame:
    """Свести прошлые взаимодействия к одной строке на покупателя и объявление."""

    return (
        past.filter(pl.col(TIME) < 0)
        .group_by(USER, ITEM)
        .agg(
            pl.len().alias("touches"),
            (pl.col("event_type") == "favorite").sum().alias("favorites"),
            (pl.col("event_type") == MSG).sum().alias("contacts"),
            pl.col(TIME).max().alias("latest"),
        )
        .sort(USER, ITEM)
    )


def coordinates(frame: pl.DataFrame):
    """Построить индексы разреженной матрицы и веса связей с учётом давности и частоты."""
    buyers, row = np.unique(frame[USER].to_numpy(), return_inverse=True)
    items, col = np.unique(frame[ITEM].to_numpy(), return_inverse=True)
    degree = np.bincount(row, minlength=len(buyers))
    audience = np.bincount(col, minlength=len(items))
    visits = frame["touches"].to_numpy()
    saves = frame["favorites"].to_numpy()
    msgs = frame["contacts"].to_numpy()
    age_days = -frame["latest"].to_numpy() / DAY_US
    decay = np.exp2(-age_days / 5).astype(np.float32)
    raw = 1 + 0.35 * np.log1p(visits) + 1.65 * (saves > 0) + 3.4 * (msgs > 0)
    affinity = (
        raw * (0.30 + 0.70 * decay) / (3 + audience[col]) ** 0.37 / (5 + degree[row]) ** 0.18
    ).astype(np.float32)
    return buyers, items, row, col, degree, audience, decay, raw, affinity


def _top_indices(ids: np.ndarray, values: np.ndarray, limit: int) -> np.ndarray:
    """Вернуть индексы лучших оценок, учитывая равенство на границе отбора."""
    if len(values) > limit:
        cut = np.partition(values, len(values) - limit)[-limit]
        sure = np.flatnonzero(values > cut)
        ties = np.flatnonzero(values == cut)
        remaining = limit - len(sure)
        if len(ties) > remaining:
            ties = ties[np.argsort(ids[ties], kind="stable")[:remaining]]
        take = np.concatenate((sure, ties))
    else:
        take = np.arange(len(values))
    return take[np.lexsort((ids[take], -values[take]))]


def cross_region(
    past: pl.DataFrame,
    catalog: pl.DataFrame,
    queries: pl.DataFrame,
    prior: pl.DataFrame,
    admitted: pl.DataFrame,
    *,
    global_peers: int = 5000,
    region_peers: int = 1250,
    return_depth: int = 280,
) -> pl.DataFrame:
    """Найти похожих покупателей по всей микрокатегории и собрать варианты в регионе опоры.

    Для уже включённых в admitted объявлений сохраняются и сигналы за пределами return_depth.
    """

    schema = {
        REQUEST: pl.String,
        ITEM: catalog.schema[ITEM],
        "value": pl.Float32,
        "pre_rank": pl.UInt32,
        **{k: pl.Float32 for k in DETAILS},
    }
    h = edges(past)
    if h.is_empty() or queries.is_empty():
        return pl.DataFrame(schema=schema)
    u, i, r, c, degree, audience, decay, raw, w = coordinates(h)
    shape = len(u), len(i)
    features = csr_matrix((w, (r, c)), shape=shape)
    features.sort_indices()
    square = np.bincount(r, weights=w.astype(np.float64) ** 2, minlength=len(u))
    features.data /= np.repeat(np.sqrt(square).astype(np.float32), np.diff(features.indptr))
    inverse = features.T.tocsr()
    save = h["favorites"].to_numpy() > 0
    contact = h["contacts"].to_numpy() > 0

    action = csr_matrix(((raw * (0.25 + 0.75 * decay)).astype(np.float32), (r, c)), shape=shape)
    action.sort_indices()
    recency = csr_matrix((decay, (r, c)), shape=shape)
    recency.sort_indices()
    favorite = csr_matrix((save.astype(np.uint8), (r, c)), shape=shape)
    message = csr_matrix((contact.astype(np.uint8), (r, c)), shape=shape)
    favorite.sort_indices()
    message.sort_indices()
    assert np.array_equal(action.indices, recency.indices)
    assert np.array_equal(action.indices, favorite.indices)
    assert np.array_equal(action.indices, message.indices)

    # Общие интересы считаем по всей категории. Регион ограничивает только выбор объявлений.
    regional = catalog.select(ITEM, "region_id").sort(ITEM)
    reg_ids = regional[ITEM].to_numpy()
    cp = np.searchsorted(i, reg_ids)
    known = (cp < len(i)) & (i[np.minimum(cp, len(i) - 1)] == reg_ids)
    item_region = np.full(len(i), np.iinfo(np.int64).min, dtype=np.int64)
    item_region[cp[known]] = regional["region_id"].to_numpy()[known]
    rr = item_region[c]
    known_reg = rr != np.iinfo(np.int64).min
    region_buyers = {}
    for region_id in queries["region_id"].unique().sort():
        region_buyers[region_id] = np.unique(r[known_reg & (rr == region_id)])
    q_users = queries[USER].unique()
    blocks = {
        row[USER]: set(row[ITEM])
        for row in prior.join(q_users.to_frame(), on=USER, how="semi")
        .group_by(USER)
        .agg(ITEM)
        .iter_rows(named=True)
    }
    stay = {req: set(ids) for req, ids in admitted.group_by(REQUEST).agg(ITEM).iter_rows()}
    penalty = (5 + audience) ** -0.22

    step = max(1, min(32, 3_000_000 // max(1, len(u))))
    out = []
    for rg, qs in queries.group_by("region_id", maintain_order=True):
        region_id = rg[0]
        dest = region_buyers[region_id]
        if len(dest) == 0:
            continue
        permitted = np.zeros(len(u), dtype=bool)
        permitted[dest] = True
        reqs = qs.select(REQUEST, USER, ANCHOR).rows()
        qp = np.searchsorted(u, qs[USER].to_numpy())
        ok = (qp < len(u)) & (u[np.minimum(qp, len(u) - 1)] == qs[USER].to_numpy())
        indices = np.flatnonzero(ok)
        for start in range(0, len(indices), step):
            ix = indices[start : start + step]
            sim = features[qp[ix]] @ inverse
            for j, k in enumerate(ix):
                req, buyer, anchor = reqs[k]
                lo, hi = sim.indptr[j : j + 2]
                who, val = sim.indices[lo:hi], sim.data[lo:hi]
                elig = (who != qp[k]) & (val > 0) & (degree[who] > 1)
                who, val = who[elig], val[elig]
                order = _top_indices(u[who], val, global_peers)
                who, val = who[order], val[order]
                usable = permitted[who]
                who, val = who[usable][:region_peers], val[usable][:region_peers]
                donor_col, donor_aff, donor_score, donor_recent, donor_msg, donor_save = (
                    [] for _ in range(6)
                )
                for v, s in zip(who, val):
                    a, b = action.indptr[v : v + 2]
                    js = action.indices[a:b]
                    match = item_region[js] == region_id
                    if not match.any():
                        continue
                    donor_col.append(js[match])
                    donor_aff.append(np.full(int(match.sum()), s, dtype=np.float32))
                    donor_score.append(action.data[a:b][match])
                    donor_recent.append(recency.data[a:b][match])
                    donor_msg.append(message.data[a:b][match])
                    donor_save.append(favorite.data[a:b][match])
                if not donor_col:
                    continue
                it, jx = np.unique(np.concatenate(donor_col), return_inverse=True)
                ns = len(it)
                aff = np.concatenate(donor_aff)
                power = aff**1.45
                signal = np.concatenate(donor_score)
                recent = np.concatenate(donor_recent)
                contact_v = np.concatenate(donor_msg)
                save_v = np.concatenate(donor_save)
                supp = np.bincount(jx, minlength=ns)
                strength = np.bincount(jx, weights=power * signal, minlength=ns)
                recent_sum = np.bincount(jx, weights=power * recent, minlength=ns)
                msg = np.bincount(jx, weights=power * contact_v, minlength=ns)
                fav = np.bincount(jx, weights=power * save_v, minlength=ns)
                best = np.zeros(ns, np.float32)
                np.maximum.at(best, jx, aff)
                value = (strength + 1.25 * msg + 0.45 * fav + 0.40 * recent_sum) * penalty[it]
                keys = i[it]
                denied = blocks.get(buyer, set()) | {anchor}
                valid = ~np.isin(keys, np.asarray(sorted(denied), dtype=keys.dtype))
                inds = np.flatnonzero(valid)
                rank_order = inds[np.lexsort((keys[inds], -value[inds]))]
                keep = stay.get(req, set())
                for rank, ix2 in enumerate(rank_order, start=1):
                    item = int(keys[ix2])
                    if rank <= return_depth or item in keep:
                        out.append(
                            (
                                req,
                                item,
                                value[ix2],
                                rank,
                                supp[ix2],
                                best[ix2],
                                recent_sum[ix2],
                                msg[ix2],
                                fav[ix2],
                                strength[ix2],
                                audience[it[ix2]],
                            )
                        )
    if not out:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(out, schema=schema, orient="row")
