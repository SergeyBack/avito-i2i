import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import polars as pl
from test_solution import catalog, events

from i2i.schema import DAY_US, ITEM, REQUEST, TIME, USER
from i2i.v17.dataset import MSG
from i2i.v17.history import evaluate, split
from i2i.v17.pipeline import FINAL, MODELS, load_models, run
from i2i.v17.protocol import HISTORICAL


class V17Tests(unittest.TestCase):
    """Проверки воспроизводимости ранжирования и временных границ."""

    def test_weights_cannot_cross_cutoffs(self):
        """Отклонить подмену исторических весов финальными и наоборот."""
        for name, days in [("historical", FINAL), ("final", HISTORICAL)]:
            with self.assertRaisesRegex(ValueError, "окно обучения"):
                load_models(MODELS / name, days)

    def test_day_boundary_and_catalog(self):
        """Проверить, что будущие контакты и объявления не попадают в историю и каталог."""
        t = -DAY_US
        history = events(
            [
                (1, 10, t - 1, "view"),
                (1, 12, t - 2, MSG),
                (2, 11, t - 3, "view"),
                (1, 11, t, MSG),
                (1, 12, t + 1, MSG),
                (1, 14, t + 2, MSG),
                (1, 10, t + 3, MSG),
                (1, 11, 0, "view"),
            ]
        ).join(catalog(), on=ITEM)
        contacts = (
            history.filter(pl.col("event_type") == MSG).group_by(USER, ITEM).agg(pl.col(TIME).min())
        )
        past, active, queries, prior, truth = split(history, 1, contacts)
        self.assertEqual(past[TIME].max(), -1)
        self.assertNotIn(14, active[ITEM].to_list())
        self.assertEqual(prior.rows(), [(1, 12)])
        self.assertEqual(queries["anchor_item_id"].to_list(), [10])
        self.assertEqual(truth.rows(), [("r_1_10", 11)])

    def test_candidate_recall_precedes_network(self):
        """Отличить полноту исходного списка от полноты после перестановки сетью."""
        pool = pl.DataFrame(
            {REQUEST: ["q"] * 101, ITEM: list(range(101)), "source_rrf": list(range(101))}
        )
        truth = pl.DataFrame({REQUEST: ["q", "miss"], ITEM: [0, 1]})
        with (
            patch("i2i.v17.history.folds", return_value=[(1, 1, pool, None, truth)]),
            patch("i2i.v17.history.rank", return_value=pool),
        ):
            results = evaluate(None, None)
        self.assertEqual(results["candidate_recall@100"], 0)
        self.assertEqual(results["ranked_recall@100"], 0.5)
        self.assertEqual(results["ndcg@10"], 0.5)

    def test_future_events_do_not_change_top_ten(self):
        """Проверить повторяемость и неизменность выдачи при добавлении событий после отсечения."""
        with TemporaryDirectory() as temp:
            path = Path(temp)
            items = pl.DataFrame({ITEM: list(range(10, 26))}, schema={ITEM: pl.Int32}).with_columns(
                region_id=pl.lit(7), microcat_id=pl.lit(1), location_id=pl.lit(3)
            )
            items.write_parquet(path / "catalog.parquet")
            rows = [(1, 10, -10, "view"), (1, 11, -20, "favorite"), (1, 12, -30, MSG)]
            rows.extend((2, i, -i, "view") for i in range(10, 26))
            pl.DataFrame(
                {
                    REQUEST: ["r_1_10"],
                    USER: [1],
                    "anchor_item_id": [10],
                    "anchor_view_offset_us": [-10],
                },
                schema_overrides={USER: pl.Int32, "anchor_item_id": pl.Int32},
            ).write_parquet(path / "requests.parquet")
            out = path / "answer.csv"

            def predict(extra):
                """Пересобрать историю с дополнительными событиями и прочитать результат полного запуска."""
                events(rows + extra).join(items, on=ITEM).write_parquet(path / "history.parquet")
                run(path, out)
                return pl.read_csv(out)["item_ids"].item().split()

            first = predict([])
            self.assertEqual(len(first), 10)
            self.assertTrue(set(first).isdisjoint({"10", "12"}))
            self.assertEqual(predict([(1, int(first[0]), 0, MSG), (1, 25, 1, "favorite")]), first)
            self.assertEqual(predict([]), first)
