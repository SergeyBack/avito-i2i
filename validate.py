import argparse
import json
from pathlib import Path

from i2i.v17.history import evaluate
from i2i.v17.pipeline import MODELS, load_models
from i2i.v17.protocol import HISTORICAL


def main():
    parser = argparse.ArgumentParser(description="Проверить исторические веса v17 на T−1")
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=MODELS / "historical")
    args = parser.parse_args()
    result = evaluate(args.data, load_models(args.models, HISTORICAL))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
