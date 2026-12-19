import argparse
import json
import os
from pathlib import Path

for variable in (
    "POLARS_MAX_THREADS",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(variable, "1")


def main():
    """Сформировать и проверить CSV для основного или расширенного набора запросов."""
    parser = argparse.ArgumentParser(description="Сформировать и проверить рекомендации Avito I2I")
    parser.add_argument("--data", type=Path, default=Path("data"), help="Папка с исходными Parquet")
    parser.add_argument("--output", type=Path, help="Путь для сохранения CSV")
    parser.add_argument("--extra", action="store_true", help="Использовать requests_extra.parquet")
    parser.add_argument("--models", type=Path, help="Каталог финальных весов v17")
    args = parser.parse_args()
    output = args.output or Path("answer_extra.csv" if args.extra else "answer.csv")
    if output.suffix.lower() != ".csv":
        parser.error("Укажите файл с расширением .csv")
    from i2i.v17.pipeline import run

    report = run(args.data, output, args.extra, args.models)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
