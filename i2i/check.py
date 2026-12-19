import argparse
import csv
import hashlib
import json
from pathlib import Path

import polars as pl

GROUP = ["microcat_id", "region_id"]
PAIR = ["user_id", "item_id"]
MAX_BYTES = 5_000_000


def _read_answer(path: Path) -> pl.DataFrame:
    """Прочитать CSV и проверить заголовок, уникальность запросов и формат списков ID."""
    ids, lists = [], []
    with path.open(encoding="utf-8", newline="") as stream:
        if stream.readline().rstrip("\r\n") != "request_id,item_ids":
            raise ValueError("Ожидается заголовок request_id,item_ids")
        for line, row in enumerate(csv.reader(stream, strict=True), 2):
            if len(row) != 2:
                raise ValueError(f"В строке {line} ожидаются два поля")
            ids.append(row[0])
            lists.append(row[1])

    frame = pl.DataFrame(
        {"request_id": ids, "item_ids": lists},
        schema={"request_id": pl.String, "item_ids": pl.String},
    )
    if frame["request_id"].n_unique() != frame.height:
        raise ValueError("Повторяется request_id")
    items = pl.col("item_ids")
    pattern = r"^(-?[0-9]+( -?[0-9]+){0,9})?$"
    _reject(frame.filter(~items.str.contains(pattern)), "Неверный формат или больше 10 ID")
    frame = frame.with_columns(items.str.extract_all(r"-?[0-9]+").cast(pl.List(pl.Int32)))
    _reject(frame.filter(items.list.n_unique() != items.list.len()), "Дубли item_id")
    return frame


def _reject(rows: pl.DataFrame, message: str) -> None:
    """Сообщить число нарушений и привести пример проблемного запроса."""
    if rows.height:
        raise ValueError(f"{message} ({rows.height}), пример {rows['request_id'][0]}")


def _check_short(short: pl.DataFrame, catalog: pl.DataFrame, sent: pl.DataFrame) -> None:
    """Проверить, что короткий список содержит все доступные покупателю варианты."""
    if short.is_empty():
        return
    sizes = catalog.group_by(GROUP).len(name="size")
    blocked = (
        short.select("request_id", "user_id", "anchor_item_id", *GROUP)
        .join(sent.join(catalog, on="item_id"), on=["user_id", *GROUP])
        .filter(pl.col("item_id") != pl.col("anchor_item_id"))
        .group_by("request_id")
        .len(name="blocked")
    )
    counts = short.join(sizes, on=GROUP).join(blocked, on="request_id", how="left")
    available = pl.col("size") - 1 - pl.col("blocked").fill_null(0)
    _reject(counts.filter(pl.col("length") != available), "Выданы не все доступные объявления")


def _check(data: Path, answer: Path, extra: bool) -> dict:
    """Сверить запросы и рекомендации с каталогом и историей до момента прогноза."""
    size = answer.stat().st_size
    if not extra and size > MAX_BYTES:
        raise ValueError("Размер основного CSV превышает 5 МБ")
    predictions = _read_answer(answer)
    requests = pl.read_parquet(
        data / ("requests_extra.parquet" if extra else "requests.parquet"),
        columns=["request_id", "user_id", "anchor_item_id"],
    )
    _reject(requests.join(predictions, on="request_id", how="anti"), "Пропущенные запросы")
    _reject(predictions.join(requests, on="request_id", how="anti"), "Неизвестные запросы")
    catalog = pl.read_parquet(data / "catalog.parquet", columns=["item_id", *GROUP])
    rows = requests.join(predictions, on="request_id").join(
        catalog, left_on="anchor_item_id", right_on="item_id", how="left"
    )
    _reject(rows.filter(pl.col("region_id").is_null()), "Нет опорного объявления в каталоге")
    pairs = rows.explode("item_ids", empty_as_null=False).rename({"item_ids": "item_id"})
    _reject(
        pairs.filter(pl.col("item_id") == pl.col("anchor_item_id")), "Выдано опорное объявление"
    )
    _reject(
        pairs.join(catalog, on=["item_id", *GROUP], how="anti"),
        "Объявление неактивно или отличается микрокатегория либо регион",
    )
    sent = (
        pl.scan_parquet(data / "history.parquet")
        .filter(
            (pl.col("event_type") == "first_text_message") & (pl.col("event_time_offset_us") < 0)
        )
        .select(PAIR)
        .collect(engine="streaming")
        .join(requests.select("user_id"), on="user_id", how="semi")
        .unique()
    )
    _reject(pairs.join(sent, on=PAIR, how="semi"), "Покупатель уже писал продавцу")
    short = rows.with_columns(pl.col("item_ids").list.len().alias("length")).filter(
        pl.col("length") < 10
    )
    _check_short(short, catalog, sent)
    with answer.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "requests": rows.height,
        "short": short.height,
        "empty": short.filter(pl.col("length") == 0).height,
        "bytes": size,
        "sha256": digest,
    }


def check(data: Path, answer: Path, extra: bool = False) -> dict:
    """Вернуть статистику и SHA-256 проверенного файла или сообщить о нарушении через ValueError."""
    try:
        return _check(data, answer, extra)
    except (OSError, csv.Error, pl.exceptions.PolarsError) as error:
        raise ValueError(str(error)) from error


def publish(data, output, extra, requests, results, directory):
    """Восстановить порядок запросов и заменить выходной файл только после проверки временного CSV."""
    ranked = (
        pl.concat(results)
        if results
        else pl.DataFrame(schema={"request_id": pl.String, "item_ids": pl.String})
    )
    # Для запроса без кандидатов нужна строка с пустым полем. Валидатор сверит её с каталогом.
    result = (
        requests.select("request_id")
        .join(ranked, on="request_id", how="left", validate="1:1", maintain_order="left")
        .with_columns(pl.col("item_ids").fill_null(""))
    )
    draft = directory / "predictions.csv"
    result.write_csv(draft)
    report = check(data, draft, extra)
    draft.replace(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Проверка файла с рекомендациями")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--answer", type=Path, required=True)
    parser.add_argument("--extra", action="store_true")
    args = parser.parse_args()
    print(json.dumps(check(args.data, args.answer, args.extra), indent=2))
