from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.datasets import fetch_openml
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    StratifiedShuffleSplit,
    cross_val_predict,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from PIL import Image


@dataclass(frozen=True)
class ExperimentConfig:
    random_state: int = 42
    test_size: float = 0.2
    sample_size: int | None = 30000
    train_subset_size: int = 20000
    cv_folds: int = 5
    search_iter: int = 8
    search_cv_folds: int = 3
    n_jobs: int = -1


@dataclass(frozen=True)
class SplitData:
    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


def load_mnist_binary(sample_size: int | None = None, random_state: int = 42) -> tuple[np.ndarray, np.ndarray]:
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="auto")
    X = mnist.data.astype(np.float32)
    y = (mnist.target == "5").astype(np.uint8)

    if sample_size is None or sample_size >= len(X):
        return X, y

    splitter = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=random_state)
    sample_index, _ = next(splitter.split(X, y))
    return X[sample_index], y[sample_index]


def make_experiment_split(
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    random_state: int,
    train_subset_size: int | None = None,
) -> SplitData:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    if train_subset_size is not None and train_subset_size < len(X_train):
        subset_splitter = StratifiedShuffleSplit(
            n_splits=1,
            train_size=train_subset_size,
            random_state=random_state,
        )
        subset_index, _ = next(subset_splitter.split(X_train, y_train))
        X_train = X_train[subset_index]
        y_train = y_train[subset_index]

    return SplitData(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def _scaled_pipeline(estimator: Any):
    return make_pipeline(StandardScaler(), estimator)


def build_models(random_state: int = 42) -> dict[str, Any]:
    return {
        "Naive Bayes": GaussianNB(),
        "MLP": _scaled_pipeline(
            MLPClassifier(
                random_state=random_state,
                max_iter=200,
            )
        ),
        "SVM": _scaled_pipeline(
            LinearSVC(
                random_state=random_state,
            )
        ),
        "Logistic Regression": _scaled_pipeline(
            LogisticRegression(
                random_state=random_state,
                max_iter=1000,
            )
        ),
        "SGD": _scaled_pipeline(
            SGDClassifier(
                random_state=random_state,
            )
        ),
        "KNN": _scaled_pipeline(KNeighborsClassifier()),
        "XGBoost": XGBClassifier(
            random_state=random_state,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            n_estimators=100,
            n_jobs=-1,
        ),
    }


def evaluate_model(
    name: str,
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv: StratifiedKFold,
    n_jobs: int = -1,
) -> dict[str, Any]:
    cv_pred = cross_val_predict(model, X_train, y_train, cv=cv, n_jobs=n_jobs)
    model.fit(X_train, y_train)
    test_pred = model.predict(X_test)

    return {
        "model": name,
        "cv_accuracy": accuracy_score(y_train, cv_pred),
        "test_accuracy": accuracy_score(y_test, test_pred),
        "cv_gap": abs(accuracy_score(y_train, cv_pred) - accuracy_score(y_test, test_pred)),
        "cv_predictions": cv_pred,
        "test_predictions": test_pred,
        "fitted_model": model,
    }


def evaluate_all_models(
    models: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    cv_folds: int,
    random_state: int,
    n_jobs: int = -1,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    raw_results: dict[str, dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []

    for name, model in models.items():
        result = evaluate_model(name, model, X_train, y_train, X_test, y_test, cv=cv, n_jobs=n_jobs)
        raw_results[name] = result
        rows.append(
            {
                "model": name,
                "cv_accuracy": result["cv_accuracy"],
                "test_accuracy": result["test_accuracy"],
                "cv_gap": result["cv_gap"],
            }
        )

    ranking = pd.DataFrame(rows).sort_values(["cv_accuracy", "test_accuracy"], ascending=[False, False]).reset_index(drop=True)
    return ranking, raw_results


def rank_by_gap(ranking: pd.DataFrame) -> pd.DataFrame:
    return ranking.sort_values(["cv_gap", "test_accuracy"], ascending=[True, False]).reset_index(drop=True)


def get_top_models(ranking: pd.DataFrame, n: int = 3) -> list[str]:
    return ranking.head(n)["model"].tolist()


def get_search_space(name: str):
    if name == "Logistic Regression":
        return {
            "logisticregression__C": loguniform(1e-3, 1e2),
            "logisticregression__solver": ["lbfgs"],
        }
    if name == "SGD":
        return {
            "sgdclassifier__loss": ["hinge", "log_loss", "modified_huber"],
            "sgdclassifier__alpha": loguniform(1e-6, 1e-2),
            "sgdclassifier__penalty": ["l2", "l1", "elasticnet"],
            "sgdclassifier__learning_rate": ["optimal", "invscaling", "adaptive"],
        }
    if name == "SVM":
        return {
            "linearsvc__C": loguniform(1e-3, 1e2),
            "linearsvc__loss": ["squared_hinge"],
            "linearsvc__dual": ["auto"],
        }
    if name == "MLP":
        return {
            "mlpclassifier__hidden_layer_sizes": [(50,), (100,), (50, 50), (100, 50)],
            "mlpclassifier__alpha": loguniform(1e-6, 1e-2),
            "mlpclassifier__learning_rate_init": loguniform(1e-4, 1e-1),
            "mlpclassifier__activation": ["relu", "tanh"],
        }
    if name == "KNN":
        return {
            "kneighborsclassifier__n_neighbors": randint(3, 16),
            "kneighborsclassifier__weights": ["uniform", "distance"],
            "kneighborsclassifier__p": [1, 2],
        }
    if name == "XGBoost":
        return {
            "n_estimators": randint(50, 200),
            "max_depth": randint(3, 8),
            "learning_rate": loguniform(1e-2, 3e-1),
            "subsample": uniform(0.6, 0.4),
            "colsample_bytree": uniform(0.6, 0.4),
            "min_child_weight": randint(1, 8),
            "reg_alpha": loguniform(1e-8, 1e-1),
            "reg_lambda": loguniform(1e-2, 1e2),
        }
    raise KeyError(f"No search space defined for model '{name}'")


def tune_model(
    name: str,
    model: Any,
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
    n_iter: int,
    cv_folds: int,
    n_jobs: int = -1,
) -> RandomizedSearchCV:
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=get_search_space(name),
        n_iter=n_iter,
        scoring="accuracy",
        cv=cv,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=0,
    )
    search.fit(X_train, y_train)
    return search


def fit_top_models(
    top_model_names: list[str],
    models: dict[str, Any],
    X_train: np.ndarray,
    y_train: np.ndarray,
    random_state: int,
    n_iter: int,
    cv_folds: int,
    n_jobs: int = -1,
) -> dict[str, RandomizedSearchCV]:
    tuned: dict[str, RandomizedSearchCV] = {}
    for name in top_model_names:
        tuned[name] = tune_model(name, models[name], X_train, y_train, random_state, n_iter, cv_folds, n_jobs=n_jobs)
    return tuned


def choose_best_search(tuned_models: dict[str, RandomizedSearchCV], X_test: np.ndarray, y_test: np.ndarray) -> pd.DataFrame:
    rows = []
    for name, search in tuned_models.items():
        test_accuracy = accuracy_score(y_test, search.predict(X_test))
        rows.append(
            {
                "model": name,
                "best_cv_accuracy": search.best_score_,
                "test_accuracy": test_accuracy,
                "cv_gap": abs(search.best_score_ - test_accuracy),
                "best_params": search.best_params_,
                "best_estimator": search.best_estimator_,
            }
        )
    return pd.DataFrame(rows).sort_values(["best_cv_accuracy", "test_accuracy"], ascending=[False, False]).reset_index(drop=True)


def save_model(model: Any, output_path: str | Path) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_path)
    return output_path


def load_model(model_path: str | Path) -> Any:
    return joblib.load(model_path)


def preprocess_canvas_image(image_array: np.ndarray) -> np.ndarray:
    image = Image.fromarray(image_array.astype(np.uint8)).convert("L")
    pixels = np.array(image)
    mask = pixels > 12

    if mask.any():
        rows, cols = np.where(mask)
        left, right = cols.min(), cols.max() + 1
        top, bottom = rows.min(), rows.max() + 1
        image = image.crop((left, top, right, bottom))

    try:
        resampling = Image.Resampling.LANCZOS
    except AttributeError:  # pragma: no cover
        resampling = Image.LANCZOS

    image.thumbnail((20, 20), resampling)
    canvas = Image.new("L", (28, 28), 0)
    offset_x = (28 - image.width) // 2
    offset_y = (28 - image.height) // 2
    canvas.paste(image, (offset_x, offset_y))
    return np.array(canvas, dtype=np.float32).reshape(1, -1)


def predict_digit(model: Any, image_array: np.ndarray) -> tuple[bool, float | None]:
    features = preprocess_canvas_image(image_array)
    prediction = bool(model.predict(features)[0])
    confidence: float | None = None

    if hasattr(model, "predict_proba"):
        probability = model.predict_proba(features)[0]
        confidence = float(probability[1])
    elif hasattr(model, "decision_function"):
        score = model.decision_function(features)
        confidence = float(np.ravel(score)[0])

    return prediction, confidence


def build_experiment_report(
    config: ExperimentConfig,
) -> tuple[SplitData, pd.DataFrame, dict[str, dict[str, Any]], list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X, y = load_mnist_binary(sample_size=config.sample_size, random_state=config.random_state)
    split = make_experiment_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        train_subset_size=config.train_subset_size,
    )
    models = build_models(random_state=config.random_state)
    ranking, raw_results = evaluate_all_models(
        models=models,
        X_train=split.X_train,
        y_train=split.y_train,
        X_test=split.X_test,
        y_test=split.y_test,
        cv_folds=config.cv_folds,
        random_state=config.random_state,
        n_jobs=config.n_jobs,
    )
    gap_ranking = rank_by_gap(ranking)
    top_models = get_top_models(ranking, n=3)
    tuned = fit_top_models(
        top_model_names=top_models,
        models=models,
        X_train=split.X_train,
        y_train=split.y_train,
        random_state=config.random_state,
        n_iter=config.search_iter,
        cv_folds=config.search_cv_folds,
        n_jobs=config.n_jobs,
    )
    tuned_report = choose_best_search(tuned, split.X_test, split.y_test)

    second_split = make_experiment_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state + 1,
        train_subset_size=config.train_subset_size,
    )
    second_split_rows = []
    final_models: dict[str, Any] = {}
    for _, row in tuned_report.iterrows():
        name = row["model"]
        best_estimator = row["best_estimator"]
        best_estimator.fit(second_split.X_train, second_split.y_train)
        test_accuracy = accuracy_score(second_split.y_test, best_estimator.predict(second_split.X_test))
        second_split_rows.append(
            {
                "model": name,
                "new_test_accuracy": test_accuracy,
                "best_estimator": best_estimator,
            }
        )
        final_models[name] = best_estimator

    second_split_report = pd.DataFrame(second_split_rows).sort_values("new_test_accuracy", ascending=False).reset_index(drop=True)
    return split, ranking, raw_results, top_models, gap_ranking, tuned_report, second_split_report
