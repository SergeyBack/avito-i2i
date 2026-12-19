from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

DAY_US = 86_400_000_000
HISTORICAL = (9, 8, 7, 6, 5, 4, 3)
CALIBRATION = 2
VALIDATION = 1

SEEDS = (2026, 2027, 2028)


def sha(path):
    """Вычислить SHA-256 файла без загрузки всего содержимого в память."""
    with open(path, "rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def save_json(path, data):
    """Записать JSON через временный файл в том же каталоге."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
        tmp = f.name
    os.replace(tmp, path)


def compact(path, df, *, compression_level=5):
    """Сохранить таблицу в сжатом Parquet и опубликовать её после завершения записи."""
    path = Path(path)
    tmp = path.with_suffix(".inprogress.parquet")
    df.write_parquet(
        tmp, compression="zstd", compression_level=compression_level, row_group_size=65_536
    )
    os.replace(tmp, path)


def freeze(path, payload):
    """Сохранить параметры первого запуска и отклонить продолжение с другими входными данными."""
    if Path(path).exists():
        if json.loads(Path(path).read_text()) != json.loads(json.dumps(payload)):
            raise ValueError(f"resume refused: immutable inputs changed in {path}")
    else:
        save_json(path, payload)


def verify(base, hashes):
    """Сверить наличие и контрольные суммы файлов модели с манифестом."""
    for name, digest in hashes.items():
        p = base / name
        if not p.is_file() or sha(p) != digest:
            raise ValueError(f"missing or incorrect checkpoint file {p}")
