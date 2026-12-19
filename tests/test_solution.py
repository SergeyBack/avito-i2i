import unittest
from math import log2
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from i2i.check import check
from i2i.pipeline import run
from i2i.ranking import top_ten
from i2i.validation import DAY_US, make_split, metrics


def events(rows):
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
    def test_full_idcg_and_missed_request(self):
        truth = pl.DataFrame({"request_id": ["a", "a", "b"], "item_id": [11, 12, 14]})
        ranking = pl.DataFrame({"request_id": ["a"], "item_id": [11]})
        result = metrics(truth, ranking)
        self.assertAlmostEqual(result["ndcg@10"], 0.5 / (1 + 1 / log2(3)))
        self.assertEqual(result["recall@100"], 0.25)

    def test_contact_window_and_exclusions(self):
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
        _, _, labels = make_split(history, catalog())
        self.assertEqual(labels.rows(), [("r_1_10", 11)])

    def test_ties_and_limit_per_request(self):
        frame = pl.DataFrame(
            {"request_id": ["a"] * 12 + ["b"], "item_id": list(range(11, -1, -1)) + [-1]}
        )
        result = dict(top_ten(frame, np.ones(13)).iter_rows())
        self.assertEqual(result, {"a": "0 1 2 3 4 5 6 7 8 9", "b": "-1"})

    @unittest.skipUnless(
        (Path(__file__).resolve().parents[1] / "models").exists(), "Требуются веса v5"
    )
    def test_prediction_with_short_catalog(self):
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
