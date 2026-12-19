from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

from i2i.schema import ITEM, KEY, REQUEST

from .features import add_context
from .features import names as feature_names
from .protocol import sha

X = pl.col
TARGET = "target"


@dataclass(frozen=True)
class Shard:
    """Один файл кандидатов за определённый день с числом строк и контрольной суммой."""

    day: int
    path: Path
    digest: str
    rows: int


class Corpus:
    """Чтение полных групп кандидатов и разметки по дням без загрузки всего набора в память."""

    def __init__(self, base, days):
        """Собрать список непустых файлов и проверить, что схема признаков совпадает для всех дат."""
        self.base = Path(base)
        self.days = tuple(days)
        self.shards = []
        self.manifests = {}
        self.features = None
        for day in days:
            dp = self.base / f"d{day}"
            mp = dp / "manifest.json"
            m = json.loads(mp.read_text())
            if m["day"] != day:
                raise ValueError("incorrect day manifest")
            self.manifests[day] = {
                "manifest_sha": sha(mp),
                "hashes": m["hashes"],
                "queries": m["queries"],
                "quota": m.get("sampling_quota", 0),
            }
            for name, digest in sorted(m["hashes"].items()):
                if not name.startswith("pool-"):
                    continue
                path = dp / name
                n = pq.ParquetFile(path).metadata.num_rows
                fs = feature_names(pl.read_parquet_schema(path))
                if self.features is None:
                    self.features = fs
                elif self.features != fs:
                    raise ValueError(f"feature schema drift {path}")
                if n:
                    self.shards.append(Shard(day, path, digest, n))
        if not self.shards:
            raise ValueError("no valid candidate rows")
        self.rows = sum(s.rows for s in self.shards)
        self._truth = {}

    def meta(self, day, k):
        """Проверить хеш и прочитать таблицу с последовательностями или целями указанного дня."""
        p = self.base / f"d{day}" / k
        if self.manifests[day]["hashes"].get(k) != sha(p):
            raise ValueError(f"manifest verification failed for {p}")
        return pl.read_parquet(p)

    def truth(self, day):
        """Загрузить и закешировать все уникальные целевые пары дня до ограничения кандидатами."""
        if day not in self._truth:
            data = self.meta(day, "truth.parquet").select(KEY)
            if data.select(KEY).n_unique() != len(data):
                raise ValueError("duplicate expected truth rows")
            self._truth[day] = data
        return self._truth[day]

    def read(self, s, *, labeled):
        """Проверить файл, добавить признаки списка и при необходимости присоединить метки."""
        if sha(s.path) != s.digest:
            raise ValueError(f"shard SHA differs: {s.path}")
        f = pl.read_parquet(s.path).sort([REQUEST, ITEM])
        if len(f) != s.rows or f.select(KEY).n_unique() != s.rows:
            raise ValueError(f"duplicate candidate keys or row loss: {s.path}")
        f = add_context(f)
        if labeled:
            f = f.join(
                self.truth(s.day).with_columns(pl.lit(1.0, dtype=pl.Float32).alias(TARGET)),
                on=KEY,
                how="left",
                validate="1:1",
                maintain_order="left",
            ).with_columns(X(TARGET).fill_null(0))
        return f

    def contract(self):
        """Вернуть даты, схему и хеши, определяющие обучающую выборку."""
        return {
            "days": list(self.days),
            "rows": self.rows,
            "features": self.features,
            "manifest_sha": {str(k): v["manifest_sha"] for k, v in self.manifests.items()},
        }


def float_features(frame, names, *, order="c"):
    """Собрать матрицу float32 с порядком столбцов, заданным моделью."""
    f = frame.select([X(n).cast(pl.Float32) for n in names])
    return f.to_numpy(order=order)


def contiguous(req):
    """Найти границы групп и отклонить запросы, разбитые на несмежные блоки."""
    stops = np.r_[0, np.flatnonzero(req[1:] != req[:-1]) + 1, len(req)]
    if len(set(req[stops[:-1]].tolist())) != len(stops) - 1:
        raise ValueError("groups not contiguous")
    return stops
