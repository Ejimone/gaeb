from __future__ import annotations

import argparse
import webbrowser
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


DATASET_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
DATASET_PATH = Path("data/iris.csv")
TARGET_COLUMN = "species"
RANDOM_FOREST_NAME = "Random Forest"
ARTIFACTS_DIR = Path("artifacts")
MODEL_FILENAME = "best_model.joblib"


@dataclass
class EvaluationResult:
    model: object
    accuracy: float
    report: str
    predictions: object


def load_dataset(path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load tabular data from a local CSV file."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download it first or update DATASET_PATH."
        )
    return pd.read_csv(path)


def build_models() -> dict[str, object]:
    """Return all algorithms to compare."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        ),
        "SVM": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("classifier", SVC(kernel="rbf", C=1.0, gamma="scale")),
            ]
        ),
        RANDOM_FOREST_NAME: RandomForestClassifier(n_estimators=200, random_state=42),
    }


def compare_models(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, EvaluationResult]:
    """Fit each algorithm and collect metrics for comparison."""
    evaluations: dict[str, EvaluationResult] = {}

    for name, model in build_models().items():
        model.fit(x_train, y_train)
        predictions = model.predict(x_test)
        evaluations[name] = EvaluationResult(
            model=model,
            accuracy=accuracy_score(y_test, predictions),
            report=classification_report(y_test, predictions),
            predictions=predictions,
        )

    return evaluations


def plot_confusion_matrices(
    evaluations: dict[str, EvaluationResult], y_test: pd.Series, output_dir: Path
) -> Path:
    """Create and save confusion matrices for every evaluated algorithm."""
    classes = sorted(y_test.unique())
    figure, axes = plt.subplots(1, len(evaluations), figsize=(5 * len(evaluations), 4))

    if len(evaluations) == 1:
        axes = [axes]

    for axis, (name, result) in zip(axes, evaluations.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test,
            result.predictions,
            labels=classes,
            ax=axis,
            cmap="Blues",
            colorbar=False,
        )
        axis.set_title(f"{name}\nAccuracy: {result.accuracy:.3f}")

    figure.tight_layout()
    output_path = output_dir / "confusion_matrices.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def plot_feature_importance(
    random_forest_model: RandomForestClassifier,
    feature_names: list[str],
    output_dir: Path,
) -> Path:
    """Create and save a Random Forest feature importance plot."""
    importances = pd.Series(random_forest_model.feature_importances_, index=feature_names)
    importances = importances.sort_values(ascending=True)

    figure, axis = plt.subplots(figsize=(8, 4))
    importances.plot(kind="barh", ax=axis, color="#1f77b4")
    axis.set_title("Random Forest Feature Importance")
    axis.set_xlabel("Importance")
    figure.tight_layout()

    output_path = output_dir / "random_forest_feature_importance.png"
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
    return output_path


def save_trained_model(
    model_name: str, model: object, feature_columns: list[str], output_dir: Path
) -> Path:
    """Persist the selected model so it can be loaded and reused later."""
    payload = {
        "model_name": model_name,
        "model": model,
        "feature_columns": feature_columns,
        "target_column": TARGET_COLUMN,
    }
    output_path = output_dir / MODEL_FILENAME
    joblib.dump(payload, output_path)
    return output_path


def train_and_evaluate(
    dataframe: pd.DataFrame,
) -> tuple[dict[str, EvaluationResult], str, Path, Path, Path]:
    """Train models, compare them, plot results, and save best model."""
    features = dataframe.drop(columns=[TARGET_COLUMN])
    target = dataframe[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    evaluations = compare_models(x_train, x_test, y_train, y_test)
    best_model_name, best_result = max(
        evaluations.items(), key=lambda item: item[1].accuracy
    )

    output_dir = ARTIFACTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    confusion_plot_path = plot_confusion_matrices(evaluations, y_test, output_dir)

    random_forest_model = evaluations[RANDOM_FOREST_NAME].model
    if not isinstance(random_forest_model, RandomForestClassifier):
        raise TypeError("Random Forest model has unexpected type")

    feature_importance_path = plot_feature_importance(
        random_forest_model,
        list(features.columns),
        output_dir,
    )

    model_path = save_trained_model(
        best_model_name,
        best_result.model,
        list(features.columns),
        output_dir,
    )

    return (
        evaluations,
        best_model_name,
        confusion_plot_path,
        feature_importance_path,
        model_path,
    )


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for optional behavior."""
    parser = argparse.ArgumentParser(
        description="Train and compare Iris classifiers, then save artifacts."
    )
    parser.add_argument(
        "--open-images",
        action="store_true",
        help="Open generated PNG plots in your default system viewer.",
    )
    return parser.parse_args()


def open_generated_images(image_paths: list[Path]) -> None:
    """Open image files in the default system viewer/browser."""
    for image_path in image_paths:
        webbrowser.open(image_path.resolve().as_uri())


def main() -> None:
    args = parse_args()
    dataframe = load_dataset()
    (
        evaluations,
        best_model_name,
        confusion_plot_path,
        feature_importance_path,
        model_path,
    ) = train_and_evaluate(dataframe)

    dataset_source = DATASET_PATH.resolve()
    confusion_plot_abs = confusion_plot_path.resolve()
    feature_importance_abs = feature_importance_path.resolve()
    model_abs = model_path.resolve()

    print(f"Dataset source: {dataset_source}")
    print(f"Loaded rows: {len(dataframe)}")
    print(f"Loaded columns: {list(dataframe.columns)}")
    print("Class counts:")
    print(dataframe[TARGET_COLUMN].value_counts().to_string())

    print("\nModel comparison:")
    for model_name, result in evaluations.items():
        print(f"- {model_name}: accuracy={result.accuracy:.4f}")

    print(f"\nBest model: {best_model_name}")

    print("\nDetailed classification reports:")
    for model_name, result in evaluations.items():
        print(f"\n{model_name}")
        print(result.report)

    print("Saved artifacts:")
    print(f"- Confusion matrices plot: {confusion_plot_abs}")
    print(f"- Feature importance plot: {feature_importance_abs}")
    print(f"- Serialized best model: {model_abs}")

    if args.open_images:
        open_generated_images([confusion_plot_path, feature_importance_path])
        print("Opened image files in your default viewer.")
    else:
        print("Tip: run with --open-images to open plots automatically.")


if __name__ == "__main__":
    main()
