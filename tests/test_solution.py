import unittest
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl

from i2i.check import check
from i2i.schema import DAY_US
from i2i.v17.dataset import labels, mature_queries
from i2i.v17.pipeline import ordered, run, top_ten
from i2i.validation import metrics


def events(rows):
    """Собрать события с теми же типами идентификаторов и времени, что и в исходных данных."""
    return pl.DataFrame(
        rows,
        orient="row",
        schema={
            "user_id": pl.Int32,
            "item_id": pl.Int32,
            "event_time_offset_us": pl.Int64,
            "event_type": pl.String,
        },
    )


def catalog():
    """Создать каталог с альтернативами в двух регионах."""
    return pl.DataFrame(
        {
            "item_id": [10, 11, 12, 13, 14],
            "region_id": [7, 7, 7, 8, 7],
            "microcat_id": [1] * 5,
            "location_id": [3] * 5,
        },
        schema_overrides={
            "item_id": pl.Int32,
            "region_id": pl.Int32,
            "microcat_id": pl.Int32,
            "location_id": pl.Int32,
        },
    )


class RankingTests(unittest.TestCase):
    """Проверки разметки, метрик и итоговой выдачи."""

    def test_full_idcg_and_missed_request(self):
        """Проверить учёт пропущенной цели в IDCG и запроса без выдачи в среднем."""
        truth = pl.DataFrame({"request_id": ["a", "a", "b"], "item_id": [11, 12, 14]})
        ranking = pl.DataFrame({"request_id": ["a"], "item_id": [11]})
        result = metrics(truth, ranking)
        self.assertAlmostEqual(result["ndcg@10"], 0.5 / (1 + 1 / log2(3)))
        self.assertEqual(result["recall@100"], 0.25)

    def test_contact_window_and_exclusions(self):
        """Проверить границы суток, исключение опоры, другого региона и прошлого контакта."""
        message = "first_text_message"
        history = events(
            [
                (1, 10, -10, "view"),
                (1, 12, -2, message),
                (1, 11, 0, message),
                (1, 12, 1, message),
                (1, 10, 2, message),
                (1, 13, 3, message),
                (1, 14, DAY_US, message),
            ]
        )
        past = history.filter(pl.col("event_time_offset_us") < 0)
        anchors = mature_queries(past, catalog())
        prior = past.filter(pl.col("event_type") == message).select("user_id", "item_id")
        truth = labels(history, catalog(), anchors, prior)
        self.assertEqual(truth.rows(), [("r_1_10", 11)])

    def test_ties_and_limit_per_request(self):
        """Проверить выбор меньшего ID при равенстве оценок и отдельный лимит для каждого запроса."""
        frame = pl.DataFrame(
            {"request_id": ["a"] * 12 + ["b"], "item_id": list(range(11, -1, -1)) + [-1]}
        )
        result = dict(top_ten(ordered(frame.with_columns(score=pl.lit(1.0)))).iter_rows())
        self.assertEqual(result, {"a": "0 1 2 3 4 5 6 7 8 9", "b": "-1"})

    def test_prediction_with_short_catalog(self):
        """Проверить короткую выдачу и отклонение повторного контакта валидатором."""
        with TemporaryDirectory() as temp:
            path = Path(temp)
            catalog().write_parquet(path / "catalog.parquet")
            rows = events(
                [
                    (1, 10, -5000000, "view"),
                    (1, 11, -2000000, "view"),
                    (1, 12, -1000000, "first_text_message"),
                    (2, 10, -7000000, "view"),
                    (2, 11, -1000000, "view"),
                    (2, 13, -1000000, "view"),
                    (2, 14, -900000, "view"),
                ]
            )
            rows.join(catalog(), on="item_id").write_parquet(path / "history.parquet")
            requests = pl.DataFrame(
                {
                    "request_id": ["r_1_10"],
                    "user_id": [1],
                    "anchor_item_id": [10],
                    "anchor_view_offset_us": [-5000000],
                },
                schema_overrides={"user_id": pl.Int32, "anchor_item_id": pl.Int32},
            )
            requests.write_parquet(path / "requests.parquet")
            answer = path / "answer.csv"
            report = run(path, answer)
            self.assertEqual(report["short"], 1)
            items = pl.read_csv(answer)["item_ids"].item().split()
            self.assertCountEqual(items, ["11", "14"])
            invalid = path / "invalid.csv"
            invalid.write_text("request_id,item_ids\nr_1_10,11 12\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "уже писал"):
                check(path, invalid)


def extra_data(path, mixed):
    """Создать набор с пустым запросом и при необходимости добавить обычный запрос."""
    items = catalog().filter(pl.col("item_id").is_in([10, 11] if mixed else [10]))
    items.write_parquet(path / "catalog.parquet")
    rows = [(1, 10, -5, "view")]
    if mixed:
        rows.extend([(1, 11, -3, "first_text_message"), (2, 10, -2, "view")])
    history = events(rows).join(items, on="item_id")
    history.write_parquet(path / "history.parquet")
    requests = (
        history.filter(pl.col("event_type") == "view")
        .select(
            pl.format("r_{}_10", "user_id").alias("request_id"),
            "user_id",
            pl.col("item_id").alias("anchor_item_id"),
            pl.col("event_time_offset_us").alias("anchor_view_offset_us"),
        )
        .sort("user_id", descending=True)
    )
    requests.write_parquet(path / "requests_extra.parquet")
    return requests


class ExtraTests(unittest.TestCase):
    """Проверки пустых ответов и сохранности предыдущего файла."""

    def test_only_anchor(self):
        """Проверить пустой ответ, когда в каталоге есть только опора."""
        with TemporaryDirectory() as temp:
            path = Path(temp)
            extra_data(path, False)
            answer = path / "answer.csv"
            report = run(path, answer, extra=True)
            self.assertEqual(report["empty"], 1)
            self.assertEqual(pl.read_csv(answer).rows(), [("r_1_10", "")])

    def test_all_contacted_and_nonempty_in_same_batch(self):
        """Проверить порядок строк при соседстве пустого и непустого ответов."""
        with TemporaryDirectory() as temp:
            path = Path(temp)
            extra_data(path, True)
            answer = path / "answer.csv"
            run(path, answer, extra=True)
            self.assertEqual(
                pl.read_csv(answer, infer_schema=False).rows(), [("r_2_10", "11"), ("r_1_10", "")]
            )

    def test_missing_predictions_cannot_replace_previous_file(self):
        """Проверить сохранность предыдущего файла при потере допустимых кандидатов."""
        from i2i.check import publish

        with TemporaryDirectory() as temp:
            path = Path(temp)
            requests = extra_data(path, True)
            answer = path / "answer.csv"
            answer.write_bytes(b"previous")
            with self.assertRaisesRegex(ValueError, "не все доступные"):
                publish(path, answer, True, requests, [], path)
            self.assertEqual(answer.read_bytes(), b"previous")
