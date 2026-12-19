from __future__ import annotations

import gc
import json
import os
import resource
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from i2i.schema import ITEM, REQUEST

from .dataset import SEQUENCE
from .matrices import TARGET, Corpus, contiguous, float_features
from .protocol import SEEDS, freeze, save_json, sha

BINS = 32
MISSING = 255


class Choice(nn.Module):
    """Сеть для совместной оценки кандидатов по признакам списка и последовательности действий."""

    def __init__(self, width, dropout=0.10):
        """Создать GRU, преобразование признаков и слои сравнения кандидата со списком."""
        super().__init__()
        self.token = nn.Embedding(4, 8, padding_idx=0)
        self.gru = nn.GRU(11, 24, batch_first=True)
        self.project = nn.Sequential(
            nn.Linear(width * 3, 96),
            nn.LayerNorm(96),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(96, 48),
            nn.LayerNorm(48),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.gates = nn.Linear(48, 4)
        self.score = nn.Sequential(
            nn.Linear(192, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(64, 24),
            nn.LayerNorm(24),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(24, 1),
        )

    def forward(self, features, mask, event_numeric, event_type, match, length):
        """Вернуть логиты формы [число запросов, длина списка] с маской для дополненных позиций."""
        process = torch.cat((self.token(event_type), event_numeric), dim=-1)
        h, _ = self.gru(process)
        # Позиция 0 означает отсутствие события. Реальные действия нумеруются с единицы.
        padded = F.pad(h, (0, 0, 1, 0))
        final = padded[torch.arange(h.shape[0], device=h.device), length]
        aligned = padded.gather(1, match.unsqueeze(-1).expand(-1, -1, 24))
        x = self.project(features)
        # Маска до softmax исключает дополненные позиции из весов общего представления списка.
        gates = self.gates(x).masked_fill(~mask.unsqueeze(-1), -1.0e9).softmax(dim=1)
        summary = (
            (x.view(*x.shape[:2], 4, 12) * gates.unsqueeze(-1)).sum(dim=1).flatten(start_dim=-2)
        )
        both = summary.unsqueeze(1).expand_as(x)
        combined = torch.cat(
            (x, both, x * both, final.unsqueeze(1).expand_as(aligned), aligned), dim=-1
        )
        return self.score(combined).squeeze(-1).masked_fill(~mask, -1.0e9)


def to_codes(data, thresholds):
    """Заменить числа номерами квантильных интервалов, выделив пропускам отдельный код."""
    packed = np.empty(data.shape, np.uint8)
    for k in range(data.shape[1]):
        col = data[:, k]
        v = np.searchsorted(thresholds[:, k], col, side="right").astype(np.uint8)
        v[~np.isfinite(col)] = MISSING
        packed[:, k] = v
    return packed


def restore_codes(v, bins=BINS):
    """Перевести коды в диапазон от −1 до 1 и отдельно вернуть маску пропусков."""
    missing = v == MISSING
    z = 2 * v.astype(np.float32) / np.float32(bins - 1) - np.float32(1)
    z[missing] = 0
    return z, missing.astype(np.float32)


def train_quantile(corpus):
    """Оценить пороги по равномерной выборке строк только из обучающих срезов."""
    stride = max(1, corpus.rows // 220_000)
    n = (corpus.rows - 1) // stride + 1
    sample = np.empty((n, len(corpus.features)), dtype=np.float32, order="F")
    row = ptr = 0
    for part in corpus.shards:
        frame = corpus.read(part, labeled=False)
        x = float_features(frame, corpus.features, order="fortran")
        u = x[(-row) % stride :: stride, :]
        sample[ptr : ptr + len(u), :] = u
        ptr += len(u)
        row += len(frame)
        del frame, x, u
    if row != corpus.rows or ptr != n:
        raise ValueError("quantile training sample incomplete")
    out = []
    for j in range(len(corpus.features)):
        col = sample[:, j]
        col = col[np.isfinite(col)]
        out.append(
            np.quantile(col, np.arange(1, BINS) / BINS).astype(np.float32)
            if len(col)
            else np.full(BINS - 1, np.inf, dtype=np.float32)
        )
    return np.column_stack(out)


@dataclass
class Packed:
    """Компактные признаки и границы полных списков вместе с историей каждого запроса."""

    code: np.ndarray
    items: np.ndarray
    y: np.ndarray
    ranges: np.ndarray
    traces: list
    keys: list

    def batch(self, pick):
        """Собрать тензоры выбранных запросов, дополнив списки до максимальной длины в пакете."""
        length = max(self.ranges[j + 1] - self.ranges[j] for j in pick)
        f = np.zeros((len(pick), length, 3 * self.code.shape[1]), np.float32)
        mask = np.zeros((len(pick), length), bool)
        y = np.zeros_like(mask, dtype=np.float32)
        events = np.zeros((len(pick), 32, 3), np.float32)
        token = np.zeros((len(pick), 32), np.int64)
        match = np.zeros((len(pick), length), np.int64)
        lengths = np.zeros(len(pick), np.int64)
        for k, j in enumerate(pick):
            lo, hi = self.ranges[j : j + 2]
            m = hi - lo
            z, miss = restore_codes(self.code[lo:hi])
            valid = 1 - miss
            mean = (z * valid).sum(axis=0) / np.maximum(1, valid.sum(axis=0))
            f[k, :m] = np.concatenate((z, miss, (z - mean) * valid), axis=1)
            mask[k, :m] = True
            y[k, :m] = self.y[lo:hi]
            ss, kk, age, gap, anchor = self.traces[j]
            n = len(ss)
            lengths[k] = n
            if n:
                token[k, :n] = kk
                events[k, :n, 0] = np.log1p(age)
                events[k, :n, 1] = np.log1p(gap)
                events[k, :n, 2] = anchor
                recent = {item: i + 1 for i, item in enumerate(ss)}
                match[k, :m] = [recent.get(item, 0) for item in self.items[lo:hi]]
        return tuple(torch.from_numpy(x) for x in (f, mask, y, events, token, match, lengths))

    @classmethod
    def from_slice(cls, frame, names, thresholds, traces):
        """Закодировать таблицу со смежными группами и сопоставить им последовательности покупателя."""
        req = frame[REQUEST].to_numpy()
        stops = contiguous(req)
        keys = req[stops[:-1]].tolist()
        xx = float_features(frame, names, order="fortran")
        return cls(
            to_codes(xx, thresholds),
            frame[ITEM].to_numpy().astype(np.int32, copy=False),
            frame[TARGET].to_numpy().astype(np.float32, copy=False)
            if TARGET in frame.columns
            else np.zeros(len(frame), np.float32),
            stops,
            [traces[k] for k in keys],
            keys,
        )


def read_traces(corpus, day):
    """Проверить длины, порядок и полноту сохранённых последовательностей действий."""
    q = corpus.meta(day, "sequence.parquet").select(REQUEST, *SEQUENCE)
    result = {}
    for req, *lists in q.iter_rows():
        if req in result:
            raise ValueError("duplicate event trace")
        if all(z is None for z in lists):
            lists = [[], [], [], [], []]
        if any(z is None for z in lists) or len(set(map(len, lists))) != 1 or len(lists[0]) > 32:
            raise ValueError("invalid aligned event trace")
        if any(a < 0 for a in lists[2]) or any(b < 0 for b in lists[3]):
            raise ValueError("future or out-of-order sequence")
        result[req] = lists
    return result


def pack_train(corpus, thresholds):
    """Объединить закодированные срезы и убедиться, что каждый запрос целиком попал в один блок."""

    codes = np.empty((corpus.rows, len(corpus.features)), np.uint8)
    items = np.empty(corpus.rows, np.int32)
    y = np.empty(corpus.rows, np.float32)
    stops = [0]
    traces = []
    keys = []
    day = None
    seen = {}
    pos = 0
    for part in corpus.shards:
        if part.day != day:
            day = part.day
            expr = read_traces(corpus, day)
            seen[day] = set()
        frame = corpus.read(part, labeled=True)
        s = Packed.from_slice(frame, corpus.features, thresholds, expr)
        j = pos + len(frame)
        codes[pos:j] = s.code
        items[pos:j] = s.items
        y[pos:j] = s.y
        stops.extend((pos + s.ranges[1:]).tolist())
        traces.extend(s.traces)
        unique = set(s.keys)
        if seen[day] & unique:
            raise ValueError("whole request crossed shard boundary")
        seen[day].update(unique)
        keys.extend((day, k) for k in s.keys)
        pos = j
        del frame, s
    if pos != corpus.rows or any(
        len(seen[d]) != corpus.manifests[d]["queries"] for d in corpus.days
    ):
        raise ValueError("SetChoice missing complete groups")
    return Packed(codes, items, y, np.asarray(stops), traces, keys)


def logits(net, packed):
    """Оценить списки пакетами и вернуть по одному логиту на исходную строку без дополнений."""
    pred = np.empty(len(packed.y), np.float32)
    with torch.inference_mode():
        for step in range(0, len(packed.traces), 12):
            q = np.arange(step, min(step + 12, len(packed.traces)))
            f, m, _, evt, kind, match, length = packed.batch(q)
            p = net(f, m, evt, kind, match, length)
            for row, i in enumerate(q):
                lo, hi = packed.ranges[i : i + 2]
                pred[lo:hi] = p[row, : hi - lo].numpy()
    return pred


def _save_torch(obj, path):
    """Сохранить параметры сети через временный файл для безопасного продолжения обучения."""
    tmp = path.with_suffix(".part")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def train(root, days, out, *, threads=4, epochs=7):
    """Обучить три сети с независимой инициализацией и сохранить состояние после каждой эпохи."""
    torch.set_num_threads(threads)
    out.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(root, days)
    if any(v["quota"] for v in corpus.manifests.values()):
        raise ValueError("v17 requires every eligible complete training query")

    conf = {
        **corpus.contract(),
        "stage": "SetChoice",
        "seeds": list(SEEDS),
        "epochs": epochs,
        "bins": BINS,
        "loss": "listwise positive-normalized + .25 weighted BCE (positive weight 5)",
        "code_sha": {
            p.name: sha(p)
            for p in (
                Path(__file__),
                Path(__file__).with_name("features.py"),
                Path(__file__).with_name("dataset.py"),
            )
        },
    }
    freeze(out / "setchoice-lock.json", conf)
    f = out / "quantiles.npy"
    qmeta = out / "quantiles.json"
    if qmeta.exists():
        if sha(f) != json.loads(qmeta.read_text())["sha256"]:
            raise ValueError("quantile encoding hash mismatch")
        thresholds = np.load(f, allow_pickle=False)
    else:
        thresholds = train_quantile(corpus)
        tmp = f.with_suffix(".part")
        with tmp.open("wb") as stream:
            np.save(stream, thresholds, allow_pickle=False)
        os.replace(tmp, f)
        save_json(
            qmeta,
            {
                "sha256": sha(f),
                "stride": max(1, corpus.rows // 220_000),
                "features": corpus.features,
                "days": list(days),
                "train_only": True,
            },
        )
    ds = pack_train(corpus, thresholds)

    reports = []
    for seed in SEEDS:
        weights = out / f"setchoice-{seed}.pt"
        receipt = out / f"setchoice-{seed}.json"
        resume = out / f"setchoice-{seed}.training.pt"
        if receipt.exists():
            old = json.loads(receipt.read_text())
            if sha(weights) != old["weights_sha"]:
                raise ValueError("invalid completed SetChoice model")
            reports.append(old)
            continue
        t = perf_counter()
        torch.manual_seed(seed)
        rand = np.random.default_rng(seed)
        net = Choice(len(corpus.features))
        optim = torch.optim.AdamW(net.parameters(), lr=9.0e-4, weight_decay=0.025)
        trace = []
        offset = 0
        if resume.exists():
            prev = torch.load(resume, map_location="cpu", weights_only=True)
            if prev["stage_lock"] != sha(out / "setchoice-lock.json"):
                raise ValueError("resume from wrong training recipe")
            net.load_state_dict(prev["net"])
            optim.load_state_dict(prev["optim"])
            torch.random.set_rng_state(prev["torch_rng"])
            rand.bit_generator.state = prev["np_rng"]
            trace = prev["train"]
            offset = len(trace)
        for epoch in range(offset, epochs):
            es = perf_counter()
            sample = rand.permutation(len(ds.traces))
            net.train()
            seen = []
            for a in range(0, len(sample), 12):
                f, m, y, evt, kind, last, length = ds.batch(sample[a : a + 12])
                z = net(f, m, evt, kind, last, length)
                den = y.sum(dim=1, keepdim=True)
                pos = den[:, 0] > 0
                rank = -(y / den.clamp(min=1) * z.log_softmax(dim=1)).sum(dim=1)
                # При отсутствии целей в списке остаётся бинарная потеря по допустимым парам.
                rank = rank[pos].mean() if pos.any() else z[m].mean() * 0
                bce = F.binary_cross_entropy_with_logits(z[m], y[m], pos_weight=z.new_tensor(5.0))
                loss = rank + 0.25 * bce
                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2)
                optim.step()
                seen.append(float(loss.detach()))
            trace.append(float(np.mean(seen)))
            _save_torch(
                {
                    "stage_lock": sha(out / "setchoice-lock.json"),
                    "net": net.state_dict(),
                    "optim": optim.state_dict(),
                    "torch_rng": torch.random.get_rng_state(),
                    "np_rng": rand.bit_generator.state,
                    "train": trace,
                },
                resume,
            )
            print(
                json.dumps(
                    {
                        "stage": "SetChoice epoch",
                        "seed": seed,
                        "epoch": epoch + 1,
                        "seconds": perf_counter() - es,
                        "train_loss": trace[-1],
                    }
                ),
                flush=True,
            )
        _save_torch(net.state_dict(), weights)
        summary = {
            "stage": f"setchoice-{seed}",
            "days": list(days),
            "pairs": corpus.rows,
            "queries": len(ds.traces),
            "positives": int(ds.y.sum()),
            "epochs": epochs,
            "loss": trace,
            "parameters": sum(x.numel() for x in net.parameters()),
            "seconds": perf_counter() - t,
            "runtime_threads": threads,
            "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            "weights_sha": sha(weights),
        }
        save_json(receipt, summary)
        reports.append(summary)
        del net, optim
        gc.collect()
    report = {
        "seeds": list(SEEDS),
        "feature_count": len(corpus.features),
        "epochs": epochs,
        "train_days": list(days),
        "parts": reports,
    }
    save_json(out / "setchoice.json", report)
    return report
