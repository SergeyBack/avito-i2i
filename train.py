import argparse
from pathlib import Path

from i2i.v17.history import build
from i2i.v17.pipeline import FINAL
from i2i.v17.protocol import HISTORICAL, SEEDS, save_json, sha
from i2i.v17.setchoice import train


def main():
    """Собрать семь временных срезов и сохранить три сети с порогами квантования."""
    parser = argparse.ArgumentParser(description="Собрать семь срезов и обучить три сети SetChoice")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("output/training"))
    parser.add_argument("--historical", action="store_true", help="Обучение для проверки T−1")
    args = parser.parse_args()
    days = HISTORICAL if args.historical else FINAL
    root = args.output / ("historical" if args.historical else "final")
    models = root / "models"
    if models.exists() and any(models.iterdir()):
        parser.error("Выберите новый --output, чтобы сохранить предыдущий запуск")
    build(args.data, root / "folds", days)
    train(root / "folds", days, models)
    names = ["quantiles.json", "quantiles.npy", *[f"setchoice-{s}.pt" for s in SEEDS]]
    save_json(models / "checksums.json", {n: sha(models / n) for n in names})


if __name__ == "__main__":
    main()
