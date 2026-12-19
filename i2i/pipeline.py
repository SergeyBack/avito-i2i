from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
from catboost import CatBoost

from .activity import enrich
from .check import check
from .ranking import rerank, score, top_ten
from .retrieval import candidates
from .schema import ANCHOR, ITEM, KEY, REQUEST, USER, c
from .snapshots import EVENT, batches, prepare, read_requests
from .transitions import assemble, generate

MODELS = Path(__file__).resolve().parents[1] / "models"


def load_model(name):
    return CatBoost().load_model(str(MODELS / f"{name}.cbm"))


def load_networks():
    with np.load(MODELS / "mlp.npz") as params:
        return [[params[f"s{i}_{j}"] for j in range(5)] for i in range(2)]


def query_keys(requests):
    return requests.select(REQUEST, c(USER).alias("buyer"), c("anchor_item_id").alias(ANCHOR))


def shortlist(directory, requests):
    base_models = [load_model(name) for name in ("graph", "pair", "history")]
    retriever = load_model("retriever")
    users = requests.select(USER).unique()
    for index, (history, catalog) in enumerate(batches(directory)):
        events = history.select(EVENT)
        # Покупатель мог действовать на других рынках. Его историю сохраняем до отбора запросов.
        events.join(users, on=USER, how="semi").write_parquet(directory / f"users-{index}.parquet")
        queries = requests.join(catalog, left_on="anchor_item_id", right_on=ITEM)
        if queries.is_empty():
            continue
        pool = candidates(history, catalog, queries)
        top = score(pool, base_models)
        pairs = pool.select(KEY).join(query_keys(queries), on=REQUEST)
        # Ранги для дополнительной модели считаем на широком пуле, хотя в финале нужны только 30 строк.
        wide = generate(events, catalog, pairs)
        matrix = assemble(wide, pool)
        raw = retriever.predict(
            matrix.select(retriever.feature_names_).to_numpy(order="fortran"),
            prediction_type="RawFormulaVal",
            thread_count=1,
        )
        features = wide.with_columns(pred=pl.Series(raw))
        result = top.join(features, on=KEY, validate="1:1")
        if len(result) != len(top):
            raise ValueError("Пропущены признаки кандидатов")
        result.write_parquet(directory / f"top-{index}.parquet")
        print(f"Часть {index + 1}, запросов {len(queries)}", flush=True)


def recommend(top, events, requests, model, networks):
    pairs = top.select(KEY).join(query_keys(requests), on=REQUEST)
    activity = enrich(pairs, events)
    frame = top.join(activity, on=KEY, validate="1:1").sort(REQUEST, "pos")
    if len(frame) != len(top):
        raise ValueError("Неполная история запросов")
    return top_ten(frame, rerank(frame, model, networks))


def run(data, output, extra=False):
    requests = read_requests(data, extra)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp)
        print("Подготовка каталога и истории", flush=True)
        prepare(data, directory, 0)
        shortlist(directory, requests)
        print("Финальное ранжирование", flush=True)
        model, networks = load_model("full"), load_networks()
        results = []
        events = pl.scan_parquet(directory / "users-*.parquet")
        for path in sorted(directory.glob("top-*.parquet")):
            top = pl.read_parquet(path)
            batch = requests.join(top.select(REQUEST), on=REQUEST, how="semi")
            history = events.join(batch.select(USER).unique().lazy(), on=USER, how="semi").collect(
                engine="streaming"
            )
            results.append(recommend(top, history, batch, model, networks))
        result = requests.select(REQUEST).join(
            pl.concat(results), on=REQUEST, how="left", validate="1:1", maintain_order="left"
        )
        if result["item_ids"].null_count():
            raise ValueError("Для части запросов нет предсказаний")
        draft = directory / "predictions.csv"
        result.write_csv(draft)
        report = check(data, draft, extra)
        draft.replace(output)
        return report
