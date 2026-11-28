"""Módulo oficial de particionamento estratificado e pré-processamento sem leakage (Seção 3)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data import RANDOM_SEED, get_feature_groups, load_sanitized_data

# Proporções oficiais das partições (Treino / Validação / Teste Independente)
TRAIN_SIZE: float = 0.70
VAL_SIZE: float = 0.15
TEST_SIZE: float = 0.15

# Critério primário de seleção na validação e métricas acompanhadas (Seção 3 -> Seção 4)
PRIMARY_SELECTION_METRIC: str = "roc_auc"
TRACKED_METRICS: tuple[str, ...] = (
    "roc_auc",
    "pr_auc",
    "f1",
    "brier_score",
    "log_loss",
)


@dataclass(frozen=True)
class DataSplits:
    """Container imutável com as partições estratificadas de Treino, Validação e Teste."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series

    def assert_disjoint_indices(self) -> None:
        """Garante ausência de sobreposição de amostras entre Treino, Validação e Teste."""
        train_idx = set(self.X_train.index)
        val_idx = set(self.X_val.index)
        test_idx = set(self.X_test.index)

        if train_idx & val_idx:
            raise AssertionError("Vazamento detectado: sobreposição de índices entre Treino e Validação.")
        if train_idx & test_idx:
            raise AssertionError("Vazamento detectado: sobreposição de índices entre Treino e Teste.")
        if val_idx & test_idx:
            raise AssertionError("Vazamento detectado: sobreposição de índices entre Validação e Teste.")

        if not (
            self.X_train.index.equals(self.y_train.index)
            and self.X_val.index.equals(self.y_val.index)
            and self.X_test.index.equals(self.y_test.index)
        ):
            raise AssertionError("Desalinhamento de índices entre X e y em pelo menos uma partição.")

    def summary(self) -> pd.DataFrame:
        """Retorna tabela resumo com tamanho, proporção e prevalência alvo de cada partição."""
        total = len(self.y_train) + len(self.y_val) + len(self.y_test)
        rows = []
        for name, y_part in (
            ("Treino", self.y_train),
            ("Validação", self.y_val),
            ("Teste Independente", self.y_test),
        ):
            n_samples = len(y_part)
            n_positives = int(y_part.sum())
            rows.append(
                {
                    "particao": name,
                    "n_pacientes": n_samples,
                    "proporcao": n_samples / total,
                    "positivos": n_positives,
                    "prevalencia": float(y_part.mean()),
                }
            )
        return pd.DataFrame(rows)


def split_stratified_data(
    X: pd.DataFrame,
    y: pd.Series,
    train_size: float = TRAIN_SIZE,
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> DataSplits:
    """
    Realiza particionamento estratificado determinístico em Treino, Validação e Teste.

    O conjunto de Teste Independente é isolado na primeira etapa para garantir que
    nenhuma decisão de modelagem, imputação, escalonamento, tuning ou calibração
    utilize informações dessa partição.

    Parâmetros
    ----------
    X : pd.DataFrame
        Matriz de atributos sanitizados (N x d).
    y : pd.Series
        Vetor alvo binário alinhado a X.
    train_size : float, padrão=0.70
        Fração destinada ao conjunto de Treino.
    val_size : float, padrão=0.15
        Fração destinada ao conjunto de Validação.
    test_size : float, padrão=0.15
        Fração destinada ao conjunto de Teste Independente.
    random_state : int, padrão=RANDOM_SEED (42)
        Semente fixa de reprodutibilidade.

    Retorna
    -------
    DataSplits
        Objeto imutável contendo (X_train, y_train, X_val, y_val, X_test, y_test).
    """
    if not (train_size > 0 and val_size > 0 and test_size > 0):
        raise ValueError("train_size, val_size e test_size devem ser estritamente positivos.")
    if not math.isclose(train_size + val_size + test_size, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError(
            f"As proporções devem somar 1.0 (recebido: {train_size + val_size + test_size:.6f})."
        )
    if len(X) != len(y) or not X.index.equals(y.index):
        raise ValueError("X e y devem ter o mesmo comprimento e índices alinhados.")

    # Etapa 1: isolar imediatamente a partição de Teste Independente (15%)
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    # Etapa 2: dividir o desenvolvimento (85%) em Treino (70%) e Validação (15%)
    val_relative_size = val_size / (train_size + val_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=val_relative_size,
        stratify=y_dev,
        random_state=random_state,
    )

    splits = DataSplits(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )
    splits.assert_disjoint_indices()
    return splits


def load_and_split_data(
    data_dir: str | Path = "data",
    target_mode: str = "any_readmission",
    train_size: float = TRAIN_SIZE,
    val_size: float = VAL_SIZE,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> DataSplits:
    """Carrega a base sanitizada via `src.data` e retorna as partições estratificadas."""
    X, y = load_sanitized_data(data_dir=data_dir, target_mode=target_mode)
    return split_stratified_data(
        X=X,
        y=y,
        train_size=train_size,
        val_size=val_size,
        test_size=test_size,
        random_state=random_state,
    )


def get_stratified_cv(
    n_splits: int = 5,
    random_state: int = RANDOM_SEED,
) -> StratifiedKFold:
    """Retorna esquema determinístico de Validação Cruzada Estratificada para uso sobre o Treino."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def build_preprocessor(
    feature_groups: dict[str, list[str]] | None = None,
    *,
    sparse_output: bool = False,
    verbose_feature_names_out: bool = False,
) -> ColumnTransformer:
    """
    Constrói o `ColumnTransformer` oficial consumindo os grupos estatísticos de `src/data.py`.

    Transformações por grupo (ajustadas exclusivamente no conjunto de Treino):
    - `numeric_count` (8 colunas): SimpleImputer(median) + StandardScaler
    - `ordinal` (1 coluna — `age_years`): SimpleImputer(median) + StandardScaler
    - `nominal_categorical` (10 colunas): SimpleImputer('Missing') + OneHotEncoder(handle_unknown='ignore')
    - `medications` (23 colunas): SimpleImputer('No') + OneHotEncoder(drop='if_binary', handle_unknown='ignore')

    Parâmetros
    ----------
    feature_groups : dict[str, list[str]] | None
        Dicionário no formato de `get_feature_groups()`. Se None, usa o contrato oficial.
    sparse_output : bool, padrão=False
        Se False, retorna matriz densa compatível com todos os modelos (incluindo
        HistGradientBoosting, MLP e rotinas de interpretabilidade da Seção 5).
    verbose_feature_names_out : bool, padrão=False
        Se False, omite o prefixo do transformador em `get_feature_names_out()`.

    Retorna
    -------
    ColumnTransformer
        Transformador ainda não ajustado (`unfitted`) pronto para compor um `Pipeline`.
    """
    groups = get_feature_groups() if feature_groups is None else feature_groups
    required_keys = {"numeric_count", "ordinal", "nominal_categorical", "medications"}
    missing_keys = required_keys - set(groups.keys())
    if missing_keys:
        raise ValueError(f"Grupos de atributos ausentes em feature_groups: {sorted(missing_keys)}")

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    ordinal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=sparse_output,
                ),
            ),
        ]
    )

    medications_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="No")),
            (
                "encoder",
                OneHotEncoder(
                    drop="if_binary",
                    handle_unknown="ignore",
                    sparse_output=sparse_output,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric_count", numeric_pipeline, groups["numeric_count"]),
            ("ordinal", ordinal_pipeline, groups["ordinal"]),
            ("nominal_categorical", nominal_pipeline, groups["nominal_categorical"]),
            ("medications", medications_pipeline, groups["medications"]),
        ],
        remainder="drop",
        sparse_threshold=0.3 if sparse_output else 0.0,
        verbose_feature_names_out=verbose_feature_names_out,
    )


def build_model_pipeline(
    model: BaseEstimator,
    preprocessor: ColumnTransformer | None = None,
    *,
    sparse_output: bool = False,
    verbose_feature_names_out: bool = False,
) -> Pipeline:
    """
    Monta o `Pipeline` canônico `('preprocessor', ...) -> ('model', model)`.

    Garante que todas as estatísticas de imputação, padronização e codificação sejam
    estimadas exclusivamente sobre os dados de Treino (inclusive em cada fold de CV).
    """
    prep = (
        build_preprocessor(
            sparse_output=sparse_output,
            verbose_feature_names_out=verbose_feature_names_out,
        )
        if preprocessor is None
        else preprocessor
    )
    return Pipeline(
        steps=[
            ("preprocessor", prep),
            ("model", model),
        ]
    )


def get_transformed_feature_names(
    fitted_estimator: ColumnTransformer | Pipeline,
) -> list[str]:
    """
    Recupera os nomes ordenados das variáveis após o pré-processamento.

    Aceita tanto um `ColumnTransformer` ajustado quanto um `Pipeline` contendo o passo
    `'preprocessor'`, fornecendo o mapeamento exato exigido pela Seção 5 (coeficientes β,
    MDI, MDA e PDPs).
    """
    if isinstance(fitted_estimator, Pipeline):
        if "preprocessor" not in fitted_estimator.named_steps:
            raise KeyError("O Pipeline informado não contém o passo 'preprocessor'.")
        preprocessor = fitted_estimator.named_steps["preprocessor"]
    elif isinstance(fitted_estimator, ColumnTransformer):
        preprocessor = fitted_estimator
    else:
        raise TypeError(
            "fitted_estimator deve ser um ColumnTransformer ou Pipeline com passo 'preprocessor'."
        )

    return [str(name) for name in preprocessor.get_feature_names_out()]


@dataclass(frozen=True)
class SanityCheckReport:
    """Relatório estruturado da auditoria de sanidade do pré-processamento (Seção 3)."""

    passed: bool
    n_features_in: int
    n_features_out: int
    feature_counts_by_group: dict[str, int]
    prevalence_global: float
    prevalence_by_split: dict[str, float]
    max_prevalence_diff: float
    nan_counts: dict[str, int]
    inf_counts: dict[str, int]
    train_scaled_max_abs_mean: float
    train_scaled_max_abs_std_err: float


def _count_nan_and_inf(matrix: np.ndarray | sparse.spmatrix) -> tuple[int, int]:
    """Conta ocorrências de NaN e valores infinitos em matrizes densas ou esparsas."""
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix)
    n_nan = int(np.isnan(values).sum())
    n_inf = int(np.isinf(values).sum())
    return n_nan, n_inf


def validate_preprocessing_sanity(
    splits: DataSplits,
    preprocessor: ColumnTransformer | None = None,
    *,
    prevalence_tol: float = 0.005,
    scaling_tol: float = 1e-6,
) -> SanityCheckReport:
    """
    Executa a auditoria formal de sanidade do particionamento e do pré-processamento:
    1. Garante ausência de sobreposição de índices entre Treino, Validação e Teste.
    2. Verifica preservação da prevalência da classe positiva nos três subconjuntos.
    3. Ajusta o `ColumnTransformer` exclusivamente em `X_train` e transforma as 3 partições.
    4. Valida ausência absoluta de `NaN` e infinitos após transformação.
    5. Valida consistência dimensional e unicidade dos nomes em `get_feature_names_out()`.
    6. Confirma que as variáveis numéricas/ordinais no Treino possuem média ≈ 0 e desvio ≈ 1.
    """
    # 1. Disjunção e alinhamento de índices
    splits.assert_disjoint_indices()

    # 2. Preservação da prevalência alvo
    total_n = len(splits.y_train) + len(splits.y_val) + len(splits.y_test)
    total_pos = int(splits.y_train.sum() + splits.y_val.sum() + splits.y_test.sum())
    prevalence_global = total_pos / total_n
    prevalence_by_split = {
        "train": float(splits.y_train.mean()),
        "val": float(splits.y_val.mean()),
        "test": float(splits.y_test.mean()),
    }
    max_prevalence_diff = max(
        abs(prev - prevalence_global) for prev in prevalence_by_split.values()
    )
    if max_prevalence_diff > prevalence_tol:
        raise AssertionError(
            f"Desvio de prevalência excedeu a tolerância ({max_prevalence_diff:.6f} > {prevalence_tol})."
        )

    # 3. Fit exclusivo no Treino e transform em Validação e Teste
    prep = build_preprocessor() if preprocessor is None else preprocessor
    X_train_proc = prep.fit_transform(splits.X_train)
    X_val_proc = prep.transform(splits.X_val)
    X_test_proc = prep.transform(splits.X_test)

    # 4. Ausência de NaN / Inf
    nan_counts: dict[str, int] = {}
    inf_counts: dict[str, int] = {}
    for split_name, mat in (
        ("train", X_train_proc),
        ("val", X_val_proc),
        ("test", X_test_proc),
    ):
        n_nan, n_inf = _count_nan_and_inf(mat)
        nan_counts[split_name] = n_nan
        inf_counts[split_name] = n_inf
        if n_nan > 0 or n_inf > 0:
            raise AssertionError(
                f"Valores inválidos após transformação em '{split_name}': NaN={n_nan}, Inf={n_inf}."
            )

    # 5. Consistência dimensional e nomes de saída
    feature_names = get_transformed_feature_names(prep)
    n_features_out = X_train_proc.shape[1]
    if not (X_val_proc.shape[1] == n_features_out and X_test_proc.shape[1] == n_features_out):
        raise AssertionError("Número de colunas transformadas diverge entre Treino, Validação e Teste.")
    if len(feature_names) != n_features_out:
        raise AssertionError(
            f"len(get_feature_names_out())={len(feature_names)} != n_features_out={n_features_out}."
        )
    if len(set(feature_names)) != len(feature_names):
        raise AssertionError("Foram encontrados nomes duplicados em get_feature_names_out().")

    # Contagem de features geradas por grupo estatístico
    feature_counts_by_group: dict[str, int] = {}
    for group_name, transformer, _ in prep.transformers_:
        if group_name == "remainder":
            continue
        feature_counts_by_group[group_name] = len(transformer.get_feature_names_out())

    # 6. Padronização no Treino (numeric_count + ordinal ocupam as primeiras colunas)
    n_scaled = (
        feature_counts_by_group.get("numeric_count", 0)
        + feature_counts_by_group.get("ordinal", 0)
    )
    train_scaled = (
        X_train_proc[:, :n_scaled].toarray()
        if sparse.issparse(X_train_proc)
        else np.asarray(X_train_proc[:, :n_scaled])
    )
    train_scaled_max_abs_mean = float(np.max(np.abs(train_scaled.mean(axis=0))))
    train_scaled_max_abs_std_err = float(np.max(np.abs(train_scaled.std(axis=0, ddof=0) - 1.0)))
    if train_scaled_max_abs_mean > scaling_tol or train_scaled_max_abs_std_err > scaling_tol:
        raise AssertionError(
            "Falha na padronização do Treino: "
            f"max|mean|={train_scaled_max_abs_mean:.2e}, max|std-1|={train_scaled_max_abs_std_err:.2e}."
        )

    return SanityCheckReport(
        passed=True,
        n_features_in=splits.X_train.shape[1],
        n_features_out=n_features_out,
        feature_counts_by_group=feature_counts_by_group,
        prevalence_global=prevalence_global,
        prevalence_by_split=prevalence_by_split,
        max_prevalence_diff=max_prevalence_diff,
        nan_counts=nan_counts,
        inf_counts=inf_counts,
        train_scaled_max_abs_mean=train_scaled_max_abs_mean,
        train_scaled_max_abs_std_err=train_scaled_max_abs_std_err,
    )


def compute_validation_metrics(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float = 0.50,
) -> dict[str, float]:
    """
    Calcula o conjunto padronizado de métricas de validação (Seção 3 -> Seção 4).

    Critério primário de seleção: `roc_auc`.
    Métricas secundárias monitoradas: `pr_auc`, `f1` (no limiar de referência 0,50),
    `brier_score` e `log_loss`. A otimização do limiar via Risco de Bayes ocorre apenas
    na etapa de decisão (Seção 5).
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-15, 1.0 - 1e-15)
    y_pred_arr = (y_prob_arr >= threshold).astype(int)

    return {
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "f1": float(f1_score(y_true_arr, y_pred_arr, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true_arr, y_prob_arr)),
        "log_loss": float(log_loss(y_true_arr, y_prob_arr)),
    }


def get_tuning_protocol() -> dict[str, dict[str, Any]]:
    """
    Formaliza o protocolo oficial de busca de hiperparâmetros para os 3 modelos base
    (Regressão Logística L1/L2, CART, MLP) e os 2 Ensembles (Random Forest e
    Gradient Boosting), usando prefixo `model__` compatível com `build_model_pipeline()`.
    """
    return {
        "logistic_l2": {
            "family": "Regressão Logística Ridge (L2)",
            "role": "base",
            "search_strategy": "grid",
            "n_iter": None,
            "selection_metric": PRIMARY_SELECTION_METRIC,
            "tracked_metrics": TRACKED_METRICS,
            "param_space": {
                "model__C": [0.001, 0.01, 0.1, 1.0, 10.0],
                "model__max_iter": [1000],
            },
        },
        "logistic_l1": {
            "family": "Regressão Logística Lasso (L1)",
            "role": "base",
            "search_strategy": "grid",
            "n_iter": None,
            "selection_metric": PRIMARY_SELECTION_METRIC,
            "tracked_metrics": TRACKED_METRICS,
            "param_space": {
                "model__C": [0.001, 0.01, 0.1, 1.0, 10.0],
                "model__max_iter": [1000],
            },
        },
        "cart": {
            "family": "Árvore de Decisão (CART)",
            "role": "base",
            "search_strategy": "randomized",
            "n_iter": 30,
            "selection_metric": PRIMARY_SELECTION_METRIC,
            "tracked_metrics": TRACKED_METRICS,
            "param_space": {
                "model__criterion": ["gini", "entropy"],
                "model__max_depth": [3, 5, 8, 12, 20, None],
                "model__min_samples_leaf": [5, 20, 50, 100],
                "model__ccp_alpha": [0.0, 1e-4, 5e-4, 1e-3],
            },
        },
        "mlp": {
            "family": "Rede Neural Artificial (MLP)",
            "role": "base",
            "search_strategy": "randomized",
            "n_iter": 16,
            "selection_metric": PRIMARY_SELECTION_METRIC,
            "tracked_metrics": TRACKED_METRICS,
            "param_space": {
                "model__hidden_layer_sizes": [(64,), (128,), (128, 64), (64, 32)],
                "model__alpha": [1e-4, 1e-3, 1e-2, 1e-1],
                "model__learning_rate_init": [1e-3, 3e-3],
                "model__early_stopping": [True],
            },
        },
        "random_forest": {
            "family": "Random Forest (Bagging)",
            "role": "ensemble",
            "search_strategy": "randomized",
            "n_iter": 24,
            "selection_metric": PRIMARY_SELECTION_METRIC,
            "tracked_metrics": TRACKED_METRICS,
            "param_space": {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [8, 12, 16, None],
                "model__min_samples_leaf": [5, 15, 30],
                "model__max_features": ["sqrt", 0.3, 0.5],
            },
        },
        "gradient_boosting": {
            "family": "Gradient Boosting (LightGBM / XGBoost)",
            "role": "ensemble",
            "search_strategy": "randomized",
            "n_iter": 30,
            "selection_metric": PRIMARY_SELECTION_METRIC,
            "tracked_metrics": TRACKED_METRICS,
            "param_space": {
                "model__n_estimators": [100, 200, 300, 500],
                "model__max_depth": [3, 4, 5, 6],
                "model__learning_rate": [0.02, 0.05, 0.1],
                "model__min_child_samples": [20, 50, 100],
                "model__subsample": [0.8, 1.0],
                "model__colsample_bytree": [0.7, 1.0],
            },
        },
    }


def get_tuning_protocol_summary() -> pd.DataFrame:
    """Retorna visão tabular resumida do protocolo de busca de hiperparâmetros."""
    rows = []
    for key, spec in get_tuning_protocol().items():
        space = spec["param_space"]
        total_combos = 1
        for values in space.values():
            total_combos *= len(values)
        rows.append(
            {
                "modelo": key,
                "familia": spec["family"],
                "papel": spec["role"],
                "estrategia": spec["search_strategy"],
                "avaliacoes": total_combos if spec["n_iter"] is None else spec["n_iter"],
                "espaco_total": total_combos,
                "metrica_selecao": spec["selection_metric"],
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    splits = load_and_split_data()
    summary_df = splits.summary()
    report = validate_preprocessing_sanity(splits)
    tuning_df = get_tuning_protocol_summary()

    print("=" * 76)
    print("AUDITORIA DE SANIDADE DO PRÉ-PROCESSAMENTO — SEÇÃO 3 (src/preprocessing.py)")
    print("=" * 76)
    for row in summary_df.itertuples(index=False):
        print(
            f"• {row.particao:<18} | N = {row.n_pacientes:>6,} ({row.proporcao:>6.2%}) "
            f"| Positivos = {row.positivos:>6,} ({row.prevalencia:>6.2%})"
        )
    print("-" * 76)
    print(f"• Dimensão entrada -> saída : {report.n_features_in} -> {report.n_features_out} features")
    print(f"• Features por grupo        : {report.feature_counts_by_group}")
    print(f"• Desvio máx. prevalência   : {report.max_prevalence_diff:.6%}")
    print(f"• NaN (train/val/test)      : {report.nan_counts}")
    print(f"• Inf (train/val/test)      : {report.inf_counts}")
    print(
        f"• Padronização no Treino    : max|média|={report.train_scaled_max_abs_mean:.2e}, "
        f"max|dp-1|={report.train_scaled_max_abs_std_err:.2e}"
    )
    print(f"• Status geral da auditoria : {'APROVADO' if report.passed else 'REPROVADO'}")
    print("-" * 76)
    print("PROTOCOLO OFICIAL DE TUNING (Critério primário: ROC-AUC na Validação)")
    for row in tuning_df.itertuples(index=False):
        print(
            f"• {row.modelo:<18} | {row.papel:<8} | {row.estrategia:<10} "
            f"| {row.avaliacoes:>2} aval. (espaço={row.espaco_total:>3})"
        )
    print("=" * 76)
