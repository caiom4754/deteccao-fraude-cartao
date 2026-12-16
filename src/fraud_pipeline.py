"""Pipeline modular para detecção de fraudes em transações de cartão de crédito.

Implementa o fluxo completo de ponta a ponta:
1. Carga do dataset público (com fallback para OpenML) e diagnóstico de desbalanceamento.
2. Preparação dos dados: remoção de duplicatas, log1p em Amount, split estratificado e
   padronização com StandardScaler sem vazamento de dados.
3. Treinamento em Pipeline e comparação de Regressão Logística, Random Forest e XGBoost
   pelo Recall da fraude, Precision, F1-Score, PR-AUC e ROC-AUC.
4. Otimização de hiperparâmetros com GridSearchCV (scoring='recall') e ajuste de limiar
   de decisão (comparando 0.50 -> 0.30 e validação Out-of-Fold por custo de negócio).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from xgboost import XGBClassifier

PUBLIC_DATASET_URL = (
    "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
)
OPENML_DATASET_ID = 1597
RANDOM_STATE = 42


@dataclass(frozen=True)
class DatasetSplit:
    """Agrupa os conjuntos estratificados de treino e teste."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


def load_creditcard_data(url: str = PUBLIC_DATASET_URL) -> pd.DataFrame:
    """Carrega o dataset público de fraudes em cartão de crédito.

    Tenta primeiro o link CSV público direto e, em caso de falha de rede ou endpoint,
    recorre ao espelho oficial no OpenML (ID 1597).
    """
    try:
        df = pd.read_csv(url)
    except Exception:
        openml_bunch = fetch_openml(
            data_id=OPENML_DATASET_ID, as_frame=True, parser="auto"
        )
        df = openml_bunch.frame.copy()

    df["Class"] = df["Class"].astype(int)
    return df


def add_log_amount_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Aplica np.log1p em Amount para reduzir assimetria extrema mantendo escala positiva."""
    df_out = df.copy()
    df_out["Amount_log"] = np.log1p(df_out["Amount"].clip(lower=0))
    return df_out


def clean_and_split_data(
    df: pd.DataFrame,
    target_col: str = "Class",
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
    drop_raw_amount: bool = True,
) -> DatasetSplit:
    """Remove duplicatas exatas, cria Amount_log e divide com estratificação."""
    df_clean = df.drop_duplicates().reset_index(drop=True)
    df_clean = add_log_amount_feature(df_clean)
    if drop_raw_amount and "Amount" in df_clean.columns:
        df_clean = df_clean.drop(columns=["Amount"])

    X = df_clean.drop(columns=[target_col])
    y = df_clean[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    return DatasetSplit(X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)


def build_preprocessor(scale_cols: list[str] | None = None) -> ColumnTransformer:
    """Cria ColumnTransformer com StandardScaler nas colunas não-PCA.

    Por padrão padroniza 'Time' e 'Amount_log' mantendo V1..V28 intactas e preservando
    os nomes das colunas em DataFrame pandas para compatibilidade com SHAP.
    """
    cols = scale_cols if scale_cols is not None else ["Time", "Amount_log"]
    preprocessor = ColumnTransformer(
        transformers=[("standard_scaler", StandardScaler(), cols)],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def build_log_amount_preprocessor() -> ColumnTransformer:
    """Alternativa que aplica log1p + StandardScaler diretamente sobre Amount bruto."""
    amount_pipe = Pipeline(
        steps=[
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("time_scaler", StandardScaler(), ["Time"]),
            ("amount_log_scaler", amount_pipe, ["Amount"]),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def compute_scale_pos_weight(y_train: pd.Series | np.ndarray) -> float:
    """Calcula a razão negativos/positivos para balancear o gradiente no XGBoost."""
    y_arr = np.asarray(y_train)
    positives = int((y_arr == 1).sum())
    negatives = int((y_arr == 0).sum())
    if positives == 0:
        raise ValueError("O conjunto de treino deve conter ao menos um exemplo positivo.")
    return negatives / positives


def build_candidate_pipelines(
    y_train: pd.Series | np.ndarray,
    scale_cols: list[str] | None = None,
    random_state: int = RANDOM_STATE,
) -> dict[str, Pipeline]:
    """Instancia Pipelines (pré-processamento + modelo) com pesos balanceados."""
    pos_weight = compute_scale_pos_weight(y_train)
    models: dict[str, Any] = {
        "Regressão Logística": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            eval_metric="aucpr",
            n_jobs=-1,
            random_state=random_state,
        ),
    }
    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_cols=scale_cols)),
                ("classifier", clf),
            ]
        )
        for name, clf in models.items()
    }


def tune_pipeline_with_gridsearch(
    pipeline: Pipeline,
    param_grid: dict[str, list[Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_splits: int = 3,
    random_state: int = RANDOM_STATE,
) -> GridSearchCV:
    """Executa GridSearchCV em um Pipeline escolhendo hiperparâmetros pelo Recall."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="recall",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    return grid


def evaluate_predictions(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Calcula métricas focadas em detecção de fraude para um limiar de decisão."""
    y_true_arr = np.asarray(y_true)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "recall_fraude": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "precision_fraude": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "f1_fraude": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def find_optimal_threshold(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    min_precision: float = 0.50,
    fp_cost: float = 10.0,
    fn_cost: float = 200.0,
) -> tuple[float, pd.DataFrame]:
    """Encontra o melhor limiar combinando restrição mínima de precisão e menor custo.

    Usa uma grade de probabilidades (0.05 a 0.95) sobre previsões out-of-fold do treino
    para evitar vazamento do conjunto de teste na escolha do limiar.
    """
    y_arr = np.asarray(y_true)
    thresholds = np.round(np.arange(0.05, 0.96, 0.05), 2)
    rows: list[dict[str, float]] = []

    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
        recall = recall_score(y_arr, y_pred, zero_division=0)
        precision = precision_score(y_arr, y_pred, zero_division=0)
        f1 = f1_score(y_arr, y_pred, zero_division=0)
        total_cost = fp * fp_cost + fn * fn_cost
        rows.append(
            {
                "threshold": float(thr),
                "recall_fraude": float(recall),
                "precision_fraude": float(precision),
                "f1_fraude": float(f1),
                "fp": int(fp),
                "fn": int(fn),
                "tp": int(tp),
                "custo_estimado": float(total_cost),
            }
        )

    table = pd.DataFrame(rows)
    feasible = table[table["precision_fraude"] >= min_precision]
    candidates = feasible if not feasible.empty else table
    best_idx = candidates["custo_estimado"].idxmin()
    best_threshold = float(table.loc[best_idx, "threshold"])
    return best_threshold, table


def run_pipeline() -> None:
    """Executa o fluxo completo via linha de comando para validação rápida."""
    print("1/4 Carregando dataset público de transações...")
    df = load_creditcard_data()
    fraud_rate = df["Class"].mean() * 100
    print(f"Dataset carregado: {df.shape[0]:,} linhas | Taxa de fraude: {fraud_rate:.4f}%")

    print("2/4 Dividindo dados estratificados e aplicando log1p(Amount)...")
    split = clean_and_split_data(df)

    print("3/4 Treinando Pipelines (StandardScaler + Modelo) e comparando pelo Recall...")
    pipelines = build_candidate_pipelines(split.y_train)
    results = []
    fitted_pipelines = {}
    for name, pipe in pipelines.items():
        pipe.fit(split.X_train, split.y_train)
        y_prob = pipe.predict_proba(split.X_test)[:, 1]
        metrics = evaluate_predictions(split.y_test, y_prob, threshold=0.50)
        metrics["modelo"] = name
        results.append(metrics)
        fitted_pipelines[name] = pipe

    summary_df = (
        pd.DataFrame(results)
        .sort_values(by=["recall_fraude", "pr_auc"], ascending=False)
        .reset_index(drop=True)
    )
    print(summary_df[["modelo", "recall_fraude", "precision_fraude", "f1_fraude", "pr_auc", "roc_auc"]])

    best_name = summary_df.loc[0, "modelo"]
    best_pipe = fitted_pipelines[best_name]
    print(f"\n4/4 Comparando limiar 0.50 -> 0.30 e ajuste OOF para: {best_name}...")
    test_probs = best_pipe.predict_proba(split.X_test)[:, 1]
    print("Limiar 0.50:", evaluate_predictions(split.y_test, test_probs, threshold=0.50))
    print("Limiar 0.30:", evaluate_predictions(split.y_test, test_probs, threshold=0.30))

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    oof_probs = cross_val_predict(
        best_pipe, split.X_train, split.y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    best_thr, _ = find_optimal_threshold(split.y_train, oof_probs)
    tuned_metrics = evaluate_predictions(split.y_test, test_probs, threshold=best_thr)
    print(f"Limiar ótimo escolhido no treino (OOF): {best_thr:.2f}")
    print(f"Desempenho no teste com limiar ajustado: {tuned_metrics}")


if __name__ == "__main__":
    run_pipeline()
