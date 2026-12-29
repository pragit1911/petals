import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


def load_data(csv_path: Path):
    df = pd.read_csv(csv_path)
    # Kaggle's iris.csv includes an Id column that leaks class order.
    df = df.drop(columns=["Id", "id"], errors="ignore")
    X = df.iloc[:, :-1]
    y = df.iloc[:, -1]
    return X, y


def train(data_path: Path, model_path: Path, test_size: float, seed: int):
    X, y = load_data(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )

    clf = DecisionTreeClassifier(random_state=seed)
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"Test accuracy: {acc:.4f}\n")
    print(classification_report(y_test, preds))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    # Save feature names alongside the model so inference aligns cleanly.
    bundle = {"model": clf, "features": list(X.columns)}
    joblib.dump(bundle, model_path)
    print(f"Saved model to {model_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Train an Iris decision tree classifier."
    )
    parser.add_argument(
        "--data", type=Path, default=Path("data/iris.csv")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("models/iris_tree.joblib")
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train(args.data, args.out, args.test_size, args.seed)


if __name__ == "__main__":
    main()
