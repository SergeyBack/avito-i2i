from collections import defaultdict
from math import fsum, log2

import polars as pl


def metrics(labels: pl.DataFrame, ranking: pl.DataFrame) -> dict[str, float | int]:
    """Усреднить NDCG и полноту по всем запросам с целями, включая запросы без выдачи.

    Строки ranking для каждого запроса должны идти в порядке показа.
    """
    relevant = defaultdict(set)
    for req, item in labels.select("request_id", "item_id").iter_rows():
        relevant[req].add(item)
    top = ranking.group_by("request_id").agg(pl.col("item_id").head(100))
    discount = [1 / log2(i + 2) for i in range(10)]
    ndcg, recall, recall10 = [], [], []
    for req, items in top.iter_rows():
        if req not in relevant:
            continue
        if len(set(items)) != len(items):
            raise ValueError(f"Повтор объявления в выдаче {req}")
        targets = relevant[req]
        dcg = fsum(weight for item, weight in zip(items, discount) if item in targets)
        # В знаменатель входят и цели, которых не было среди кандидатов.
        ndcg.append(dcg / fsum(discount[: len(targets)]))
        recall10.append(len(targets.intersection(items[:10])) / len(targets))
        recall.append(len(targets.intersection(items)) / len(targets))

    total = len(relevant)
    return {
        "ndcg@10": fsum(ndcg) / total if total else 0.0,
        "recall@10": fsum(recall10) / total if total else 0.0,
        "recall@100": fsum(recall) / total if total else 0.0,
        "requests": total,
    }
