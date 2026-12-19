import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import polars as pl
import torch

from i2i.check import publish
from i2i.schema import ITEM, KEY, MARKET, REQUEST, TIME, USER, c
from i2i.snapshots import read_requests

from .candidates import MICRO, build_union
from .dataset import ANCHOR, META, MSG, SEQUENCE, sequences
from .features import add_context
from .latent import enrich, fit
from .protocol import SEEDS, verify
from .setchoice import Choice, Packed, logits

MODELS = Path(__file__).resolve().parents[2] / "models" / "v17"
FINAL = (8, 7, 6, 5, 4, 3, 2)


def load_models(directory, days):
    """Проверить файлы и даты обучения, загрузить пороги и три сети SetChoice на CPU."""
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    verify(directory, json.loads((directory / "checksums.json").read_text()))
    metadata = json.loads((directory / "quantiles.json").read_text())
    if tuple(metadata["days"]) != days:
        raise ValueError("Неверное окно обучения для этого среза")
    names = metadata["features"]
    thresholds = np.load(directory / "quantiles.npy", allow_pickle=False)
    if thresholds.shape != (31, len(names)):
        raise ValueError("Некорректная форма матрицы квантилей")
    nets = []
    for seed in SEEDS:
        net = Choice(len(names))
        net.load_state_dict(
            torch.load(directory / f"setchoice-{seed}.pt", map_location="cpu", weights_only=True)
        )
        nets.append(net.eval())
    return names, thresholds, nets


def features(history, catalog, queries, prior):
    """Найти допустимых кандидатов и добавить признаки ALS по событиям строго до отсечения."""
    past = history.filter(c(TIME) < 0)
    pool = build_union(past, catalog, queries, prior=prior)
    if pool.is_empty():
        return pool
    return enrich(pool, past, catalog, queries, prior, fit(past)).sort(KEY)


def rank(frame, sequence, models):
    """Оценить целые списки тремя сетями и отсортировать кандидатов по среднему логиту."""
    names, thresholds, nets = models
    traces = {
        request: seq if all(v is not None for v in seq) else [[], [], [], [], []]
        for request, *seq in sequence.select(REQUEST, *SEQUENCE).iter_rows()
    }
    parts = []
    # Делим по запросам, иначе средние признаки и контекст списка зависели бы от границы пакета.
    groups = frame.select(REQUEST).unique(maintain_order=True).with_row_index("group")
    numbered = frame.join(groups, on=REQUEST, validate="m:1", maintain_order="left")
    for block in numbered.with_columns(chunk=c("group") // 192).partition_by(
        "chunk", maintain_order=True
    ):
        packed = Packed.from_slice(add_context(block), names, thresholds, traces)
        scores = np.column_stack([logits(net, packed) for net in nets]).mean(
            axis=1, dtype=np.float32
        )
        if not np.isfinite(scores).all():
            raise ValueError("Некорректные оценки SetChoice")
        parts.append(block.select(KEY).with_columns(score=pl.Series(scores)))
    return ordered(pl.concat(parts))


def ordered(scores):
    """Отсортировать по убыванию оценки и возрастанию знакового item_id при равенстве."""
    return scores.sort([REQUEST, "score", ITEM], descending=[False, True, False])


def top_ten(ranked):
    """Собрать первые десять ID каждого упорядоченного списка в строку для CSV."""
    return ranked.group_by(REQUEST).agg(
        c(ITEM).head(10).cast(pl.String).str.join(" ").alias("item_ids")
    )


def run(data, output, extra=False, models=None):
    """Рассчитать выдачу из исходных Parquet по одной микрокатегории за раз.

    После проверки записывает CSV по пути output и возвращает статистику с SHA-256.
    """
    started = perf_counter()
    ensemble = load_models(models or MODELS / "final", FINAL)
    requests = read_requests(data, extra)
    catalog = pl.read_parquet(data / "catalog.parquet", columns=[ITEM, *META]).drop_nulls(MARKET)
    if catalog[ITEM].n_unique() != len(catalog):
        raise ValueError("В каталоге повторяются item_id")
    queries = requests.join(
        catalog.select(ITEM, *MARKET), left_on=ANCHOR, right_on=ITEM, validate="m:1"
    ).sort(REQUEST)
    if len(queries) != len(requests):
        raise ValueError("Нет опорного объявления в каталоге")
    raw = pl.scan_parquet(data / "history.parquet").filter(c(TIME) < 0)
    prior = (
        raw.filter(c("event_type") == MSG)
        .select(USER, ITEM)
        .join(queries.lazy().select(USER), on=USER, how="semi")
        .unique()
        .collect(engine="streaming")
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    results = []
    with TemporaryDirectory(dir=output.parent) as temp:
        directory = Path(temp)
        raw.select(USER, ITEM, TIME, "event_type", *META).filter(
            c(MICRO).is_in(queries[MICRO].unique().to_list())
        ).sink_parquet(
            pl.PartitionBy(directory / "history", key=MICRO, include_key=True),
            compression="lz4",
            mkdir=True,
            engine="streaming",
        )
        print(f"Подготовка данных за {perf_counter() - started:.1f} с", flush=True)
        for (cat,), batch in queries.group_by(MICRO, maintain_order=True):
            tick = perf_counter()
            history = pl.read_parquet(
                directory / "history" / f"{MICRO}={cat}", hive_partitioning=False
            )
            active = catalog.filter(c(MICRO) == cat)
            frame = features(history, active, batch, prior)
            if not frame.is_empty():
                ranked = rank(frame, sequences(history, active, batch), ensemble)
                results.append(top_ten(ranked))
            print(f"{cat} | {len(batch)} запросов | {perf_counter() - tick:.1f} с", flush=True)
            del history, frame
        return publish(data, output, extra, requests, results, directory)
