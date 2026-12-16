"""Testes unitários para o pipeline de detecção de fraudes."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.fraud_pipeline import (
    add_log_amount_feature,
    build_candidate_pipelines,
    build_preprocessor,
    clean_and_split_data,
    compute_scale_pos_weight,
    evaluate_predictions,
    find_optimal_threshold,
    tune_pipeline_with_gridsearch,
)


def _make_synthetic_df(n_rows: int = 250) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    data = {
        "Time": rng.uniform(0, 172800, size=n_rows),
        "Amount": rng.exponential(scale=80, size=n_rows),
    }
    for idx in range(1, 29):
        data[f"V{idx}"] = rng.normal(0, 1, size=n_rows)
    df = pd.DataFrame(data)
    df["Class"] = 0
    df.loc[:14, "Class"] = 1  # 6% exato em 250 linhas para split 80/20 e CV=3
    return df


def test_add_log_amount_and_split_preserves_stratification() -> None:
    df = _make_synthetic_df(250)
    df_with_log = add_log_amount_feature(df)
    assert "Amount_log" in df_with_log.columns
    assert np.isclose(df_with_log["Amount_log"].iloc[0], np.log1p(df["Amount"].iloc[0]))

    df_with_dup = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    split = clean_and_split_data(df_with_dup, test_size=0.2)

    assert len(split.X_train) + len(split.X_test) == 250
    assert "Amount_log" in split.X_train.columns
    assert "Amount" not in split.X_train.columns
    assert abs(split.y_train.mean() - split.y_test.mean()) < 0.01


def test_preprocessor_and_candidate_pipelines_preserve_columns() -> None:
    df = _make_synthetic_df(120)
    split = clean_and_split_data(df, test_size=0.2)
    preprocessor = build_preprocessor()

    X_train_proc = preprocessor.fit_transform(split.X_train)
    X_test_proc = preprocessor.transform(split.X_test)

    assert isinstance(X_train_proc, pd.DataFrame)
    assert list(X_train_proc.columns) == list(X_test_proc.columns)
    assert set(X_train_proc.columns) == set(split.X_train.columns)

    pipelines = build_candidate_pipelines(split.y_train)
    assert set(pipelines.keys()) == {"Regressão Logística", "Random Forest", "XGBoost"}
    for pipe in pipelines.values():
        assert isinstance(pipe, Pipeline)


def test_gridsearch_tuning_and_metrics() -> None:
    df = _make_synthetic_df(120)
    split = clean_and_split_data(df, test_size=0.2)
    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)),
        ]
    )
    grid = tune_pipeline_with_gridsearch(
        pipe,
        param_grid={"classifier__C": [0.1, 1.0]},
        X_train=split.X_train,
        y_train=split.y_train,
        cv_splits=3,
    )
    assert grid.scoring == "recall"
    assert hasattr(grid, "best_estimator_")

    y_true = np.array([0, 0, 0, 0, 1, 1])
    assert compute_scale_pos_weight(y_true) == 2.0

    y_prob = np.array([0.1, 0.2, 0.3, 0.6, 0.4, 0.9])
    metrics_default = evaluate_predictions(y_true, y_prob, threshold=0.5)
    assert metrics_default["tp"] == 1
    assert metrics_default["fn"] == 1
    assert metrics_default["recall_fraude"] == 0.5

    best_thr, table = find_optimal_threshold(
        y_true, y_prob, min_precision=0.5, fp_cost=10.0, fn_cost=200.0
    )
    assert 0.05 <= best_thr <= 0.95
    assert not table.empty
