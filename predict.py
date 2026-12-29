import argparse
from pathlib import Path

import joblib
import pandas as pd


def predict(model_path: Path, values: list[float]) -> str:
    bundle = joblib.load(model_path)
    clf = bundle["model"]
    features = bundle["features"]

    if len(values) != len(features):
        raise ValueError(
            f"Expected {len(features)} values ({', '.join(features)}), "
            f"got {len(values)}."
        )

    sample = pd.DataFrame([values], columns=features)
    return str(clf.predict(sample)[0])


def main():
    parser = argparse.ArgumentParser(
        description="Predict Iris species from flower measurements."
    )
    parser.add_argument(
        "--model", type=Path, default=Path("models/iris_tree.joblib")
    )
    parser.add_argument(
        "--features",
        type=float,
        nargs="+",
        default=[5.1, 3.5, 1.4, 0.2],
        help="Sepal length, sepal width, petal length, petal width (cm).",
    )
    args = parser.parse_args()

    label = predict(args.model, args.features)
    print(f"Predicted species: {label}")


if __name__ == "__main__":
    main()
