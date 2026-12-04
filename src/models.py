"""Módulo oficial de modelagem, tuning e seleção do Modelo Campeão (Seção 4).

Implementa:
- Baselines (`DummyClassifier` majoritário e estratificado);
- 3 famílias base: Regressão Logística L2/L1, CART (irrestrita e podada) e MLP (ReLU);
- 2 Ensembles: Random Forest (Bagging) e Gradient Boosting (LightGBM);
- Busca de hiperparâmetros **na partição de Validação** seguindo exatamente
  `src.preprocessing.get_tuning_protocol()`;
- Seleção formal do Modelo Campeão usando **exclusivamente** a Validação;
- Contrato de entrega para `src/evaluation.py` (Seção 5) via `ModelingArtifacts`.

Protocolo anti-leakage
----------------------
1. O `ColumnTransformer` é ajustado uma única vez em `X_train` e reutilizado por
   todos os candidatos (equivalente a reajustá-lo em cada `Pipeline`, pois o
   pré-processamento é determinístico e vê sempre o mesmo `X_train`).
2. Cada configuração é ajustada em Treino e pontuada na Validação.
3. O Modelo Campeão é escolhido antes de qualquer chamada sobre `X_test`; as
   probabilidades do Teste Independente só são geradas depois que a seleção está
   congelada (`ModelingArtifacts.selection_frozen_before_test = True`).
4. Nenhum modelo é reajustado em Treino+Validação: a Validação permanece livre
   para a pós-calibração e para a escolha do limiar τ* na Seção 5.

Uso: `python -m src.models` (executa o tuning completo e salva os artefatos).
"""

from __future__ import annotations

import copy
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.data import RANDOM_SEED
from src.preprocessing import (
    PRIMARY_SELECTION_METRIC,
    DataSplits,
    build_preprocessor,
    compute_validation_metrics,
    get_transformed_feature_names,
    get_tuning_protocol,
    load_and_split_data,
)

# Ordem canônica de apresentação (tabelas e figuras)
MODEL_ORDER: tuple[str, ...] = (
    "dummy_majority",
    "dummy_stratified",
    "logistic_l2",
    "logistic_l1",
    "cart_unrestricted",
    "cart",
    "mlp",
    "random_forest",
    "gradient_boosting",
)

MODEL_LABELS: dict[str, str] = {
    "dummy_majority": "Baseline Majoritário",
    "dummy_stratified": "Baseline Estratificado",
    "logistic_l2": "Logística Ridge ($L_2$)",
    "logistic_l1": "Logística Lasso ($L_1$)",
    "cart_unrestricted": "CART irrestrita",
    "cart": "CART podada",
    "mlp": "MLP (ReLU)",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting (LightGBM)",
}

MODEL_ROLES: dict[str, str] = {
    "dummy_majority": "baseline",
    "dummy_stratified": "baseline",
    "logistic_l2": "base",
    "logistic_l1": "base",
    "cart_unrestricted": "referencia",
    "cart": "base",
    "mlp": "base",
    "random_forest": "ensemble",
    "gradient_boosting": "ensemble",
}

# Modelos elegíveis ao título de Campeão (baselines e a CART irrestrita são referências)
CHAMPION_CANDIDATES: tuple[str, ...] = (
    "logistic_l2",
    "logistic_l1",
    "cart",
    "mlp",
    "random_forest",
    "gradient_boosting",
)

DEFAULT_OUTPUT_DIR = Path("outputs")


# ---------------------------------------------------------------------------
# 1. Estimadores base (hiperparâmetros fixos fora do espaço de busca)
# ---------------------------------------------------------------------------
def get_base_estimators(random_state: int = RANDOM_SEED) -> dict[str, BaseEstimator]:
    """
    Retorna os estimadores **não ajustados** de cada família, com os hiperparâmetros
    que ficam fixos fora do espaço de busca de `get_tuning_protocol()`.

    Decisões de solver (scikit-learn >= 1.8, onde `penalty=` está deprecado):
    - Ridge ($L_2$): `l1_ratio=0.0` + `lbfgs` (quasi-Newton, converge em ~150 iterações).
    - Lasso ($L_1$): `l1_ratio=1.0` + `liblinear` (descida coordenada). O `saga` não
      converge em `max_iter=1000` nesta base (ver `diagnose_logistic_solvers`).

    Gradient Boosting (LightGBM):
    - `num_leaves` é derivado de `max_depth` (`2**max_depth`) em `resolve_params`,
      para que a profundidade de fato controle a complexidade de cada árvore;
    - `subsample_freq=1` é obrigatório para que `subsample` (bagging) seja ativado.
    """
    return {
        "dummy_majority": DummyClassifier(strategy="prior"),
        "dummy_stratified": DummyClassifier(strategy="stratified", random_state=random_state),
        "logistic_l2": LogisticRegression(l1_ratio=0.0, solver="lbfgs", max_iter=1000),
        "logistic_l1": LogisticRegression(
            l1_ratio=1.0, solver="liblinear", max_iter=1000, random_state=random_state
        ),
        "cart_unrestricted": DecisionTreeClassifier(random_state=random_state),
        "cart": DecisionTreeClassifier(random_state=random_state),
        "mlp": MLPClassifier(
            activation="relu",
            solver="adam",
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            bootstrap=True, n_jobs=-1, random_state=random_state
        ),
        "gradient_boosting": LGBMClassifier(
            objective="binary",
            subsample_freq=1,
            n_jobs=-1,
            random_state=random_state,
            verbose=-1,
        ),
    }


def resolve_params(model_key: str, params: dict[str, Any]) -> dict[str, Any]:
    """Completa hiperparâmetros dependentes (ex.: `num_leaves = 2**max_depth` no LightGBM)."""
    resolved = dict(params)
    if model_key == "gradient_boosting" and "model__max_depth" in resolved:
        resolved["model__num_leaves"] = int(2 ** resolved["model__max_depth"])
    return resolved


def strip_prefix(params: dict[str, Any], prefix: str = "model__") -> dict[str, Any]:
    """Remove o prefixo `model__` para aplicar parâmetros direto no estimador."""
    return {k[len(prefix):] if k.startswith(prefix) else k: v for k, v in params.items()}


# ---------------------------------------------------------------------------
# 2. Utilitários de ajuste com cronometragem e captura de avisos
# ---------------------------------------------------------------------------
def positive_proba(estimator: Any, X: Any) -> np.ndarray:
    """Probabilidade da classe positiva (coluna 1 de `predict_proba`)."""
    return np.asarray(estimator.predict_proba(X))[:, 1]


def fit_with_diagnostics(estimator: BaseEstimator, X: Any, y: Any) -> dict[str, Any]:
    """
    Ajusta `estimator` in-place registrando tempo de treino, avisos de convergência
    e número de iterações (quando o estimador expõe `n_iter_`).
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        estimator.fit(X, y)
        fit_time = time.perf_counter() - t0

    convergence = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    n_iter = getattr(estimator, "n_iter_", None)
    if n_iter is not None:
        n_iter = int(np.max(np.atleast_1d(n_iter)))
    return {
        "fit_time_s": fit_time,
        "converged": len(convergence) == 0,
        "n_iter": n_iter,
        "warnings": sorted({w.category.__name__ for w in caught}),
    }


def timed_proba(estimator: Any, X: Any) -> tuple[np.ndarray, float]:
    """Retorna (probabilidades positivas, tempo de inferência em segundos)."""
    t0 = time.perf_counter()
    proba = positive_proba(estimator, X)
    return proba, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# 3. Busca de hiperparâmetros na Validação (hold-out)
# ---------------------------------------------------------------------------
@dataclass
class TuningResult:
    """Resultado da busca de um modelo: tabela de candidatos e melhor configuração."""

    model_key: str
    search_table: pd.DataFrame
    best_params: dict[str, Any]
    best_estimator: BaseEstimator
    best_fit_info: dict[str, Any]


def iter_candidates(spec: dict[str, Any], random_state: int = RANDOM_SEED) -> list[dict[str, Any]]:
    """Enumera os candidatos de acordo com a estratégia (`grid` ou `randomized`) do protocolo."""
    space = spec["param_space"]
    if spec["search_strategy"] == "grid":
        return list(ParameterGrid(space))
    if spec["search_strategy"] == "randomized":
        return list(ParameterSampler(space, n_iter=spec["n_iter"], random_state=random_state))
    raise ValueError(f"Estratégia de busca desconhecida: {spec['search_strategy']}")


def tune_on_validation(
    model_key: str,
    X_train_proc: np.ndarray,
    y_train: pd.Series,
    X_val_proc: np.ndarray,
    y_val: pd.Series,
    *,
    protocol: dict[str, dict[str, Any]] | None = None,
    random_state: int = RANDOM_SEED,
    verbose: bool = True,
) -> TuningResult:
    """
    Avalia todas as configurações do protocolo oficial (Seção 3.2): ajuste em Treino,
    pontuação na Validação. O melhor candidato maximiza ROC-AUC na Validação
    (desempate: menor Log-Loss na Validação).

    A tabela retornada registra métricas de Treino e Validação de **todos** os
    candidatos, insumo direto do diagnóstico viés-variância (gap Treino - Validação).
    """
    protocol = get_tuning_protocol() if protocol is None else protocol
    spec = protocol[model_key]
    metric = spec["selection_metric"]
    base = get_base_estimators(random_state)[model_key]

    rows: list[dict[str, Any]] = []
    best: tuple[float, float] | None = None
    best_est: BaseEstimator | None = None
    best_params: dict[str, Any] = {}
    best_info: dict[str, Any] = {}

    candidates = iter_candidates(spec, random_state)
    for i, params in enumerate(candidates):
        full_params = resolve_params(model_key, params)
        est = clone(base).set_params(**strip_prefix(full_params))
        info = fit_with_diagnostics(est, X_train_proc, y_train)
        p_val, t_pred = timed_proba(est, X_val_proc)
        p_tr = positive_proba(est, X_train_proc)
        m_val = compute_validation_metrics(y_val, p_val)
        m_tr = compute_validation_metrics(y_train, p_tr)

        row = {"candidate": i, **{k: _fmt_param(v) for k, v in full_params.items()}}
        row.update({f"val_{k}": v for k, v in m_val.items()})
        row.update({f"train_{k}": v for k, v in m_tr.items()})
        row.update(
            {
                "gap_roc_auc": m_tr["roc_auc"] - m_val["roc_auc"],
                "fit_time_s": info["fit_time_s"],
                "predict_val_time_s": t_pred,
                "converged": info["converged"],
                "n_iter": info["n_iter"],
            }
        )
        rows.append(row)

        score = (m_val[metric], -m_val["log_loss"])
        if best is None or score > best:
            best, best_est, best_params, best_info = score, est, full_params, info
        if verbose:
            print(
                f"  [{model_key}] {i + 1:>2}/{len(candidates)} "
                f"val_auc={m_val['roc_auc']:.4f} train_auc={m_tr['roc_auc']:.4f} "
                f"({info['fit_time_s']:.1f}s) {strip_prefix(params)}"
            )

    table = pd.DataFrame(rows).sort_values(f"val_{metric}", ascending=False).reset_index(drop=True)
    assert best_est is not None
    return TuningResult(model_key, table, best_params, best_est, best_info)


def _fmt_param(value: Any) -> Any:
    """Converte tuplas/None em strings legíveis para as tabelas CSV."""
    if value is None:
        return "None"
    if isinstance(value, tuple):
        return str(value)
    return value


# ---------------------------------------------------------------------------
# 4. Diagnóstico de convergência dos solvers da Regressão Logística
# ---------------------------------------------------------------------------
def diagnose_logistic_solvers(
    X_train_proc: np.ndarray,
    y_train: pd.Series,
    X_val_proc: np.ndarray,
    y_val: pd.Series,
    *,
    C: float = 1.0,
    max_iter: int = 1000,
    include_saga: bool = True,
    random_state: int = RANDOM_SEED,
) -> pd.DataFrame:
    """
    Compara os solvers `lbfgs` (L2), `liblinear` (L1/L2) e `saga` (L1/L2) no mesmo `C`,
    registrando convergência, iterações, tempo e ROC-AUC na Validação.
    """
    configs = [("L2", "lbfgs", 0.0), ("L2", "liblinear", 0.0), ("L1", "liblinear", 1.0)]
    if include_saga:
        configs += [("L2", "saga", 0.0), ("L1", "saga", 1.0)]
    rows = []
    for penalty, solver, l1_ratio in configs:
        est = LogisticRegression(
            C=C, l1_ratio=l1_ratio, solver=solver, max_iter=max_iter, random_state=random_state
        )
        info = fit_with_diagnostics(est, X_train_proc, y_train)
        p_val = positive_proba(est, X_val_proc)
        rows.append(
            {
                "penalty": penalty,
                "solver": solver,
                "C": C,
                "max_iter": max_iter,
                "n_iter": info["n_iter"],
                "converged": info["converged"],
                "fit_time_s": info["fit_time_s"],
                "val_roc_auc": compute_validation_metrics(y_val, p_val)["roc_auc"],
                "n_nonzero_coef": int(np.sum(np.abs(est.coef_) > 1e-8)),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Contrato de entrega para a Seção 5 (src/evaluation.py)
# ---------------------------------------------------------------------------
@dataclass
class ModelingArtifacts:
    """
    Interface padronizada consumida por `src/evaluation.py` (Seção 5).

    Atributos
    ---------
    pipelines : dict[str, Pipeline]
        `Pipeline(preprocessor -> model)` **ajustados apenas no Treino**, para todos os
        modelos de `MODEL_ORDER` (inclui Logística L1/L2 e o Campeão).
    val_proba, test_proba : dict[str, np.ndarray]
        Probabilidades P(Y=1|x) na Validação (para calibração e τ*) e no Teste
        Independente (geradas somente após o congelamento da seleção).
    y_val, y_test : np.ndarray
        Rótulos alinhados às probabilidades.
    val_metrics : pd.DataFrame
        Métricas de Treino e Validação de cada modelo final (índice = model_key).
    search_tables : dict[str, pd.DataFrame]
        Tabelas completas da busca de hiperparâmetros.
    best_params : dict[str, dict]
        Hiperparâmetros escolhidos por modelo.
    timings : pd.DataFrame
        Tempo de treino e de inferência (Validação e Teste) por modelo.
    champion_key : str
        Chave do Modelo Campeão (argmax ROC-AUC na Validação entre CHAMPION_CANDIDATES).
    feature_names : list[str]
        Nomes das 158 colunas pós-`ColumnTransformer` (mapa para β, MDI, MDA, PDP).
    """

    pipelines: dict[str, Pipeline]
    val_proba: dict[str, np.ndarray]
    test_proba: dict[str, np.ndarray]
    y_val: np.ndarray
    y_test: np.ndarray
    val_metrics: pd.DataFrame
    search_tables: dict[str, pd.DataFrame]
    best_params: dict[str, dict[str, Any]]
    timings: pd.DataFrame
    champion_key: str
    feature_names: list[str]
    selection_metric: str = PRIMARY_SELECTION_METRIC
    selection_frozen_before_test: bool = True
    random_state: int = RANDOM_SEED
    extra: dict[str, Any] = field(default_factory=dict)

    # --- Acesso conveniente -------------------------------------------------
    @property
    def champion_pipeline(self) -> Pipeline:
        return self.pipelines[self.champion_key]

    def get_estimator(self, model_key: str) -> BaseEstimator:
        """Estimador final (passo `model`) já ajustado."""
        return self.pipelines[model_key].named_steps["model"]

    def get_logistic_coefficients(self, model_key: str = "logistic_l1") -> pd.DataFrame:
        """
        Coeficientes β da Regressão Logística no espaço pós-pré-processamento.
        Numéricas/ordinal estão padronizadas (β por desvio-padrão); dummies One-Hot
        estão em escala 0/1 (β = variação de log-odds vs. categoria de referência).
        """
        est = self.get_estimator(model_key)
        if not isinstance(est, LogisticRegression):
            raise TypeError(f"'{model_key}' não é uma Regressão Logística.")
        coef = est.coef_.ravel()
        df = pd.DataFrame(
            {"feature": self.feature_names, "beta": coef, "abs_beta": np.abs(coef), "odds_ratio": np.exp(coef)}
        )
        df.attrs["intercept"] = float(est.intercept_[0])
        return df.sort_values("abs_beta", ascending=False).reset_index(drop=True)

    def get_native_importances(self, model_key: str | None = None) -> pd.DataFrame:
        """
        Importâncias nativas para MDI na Seção 5.
        - CART / Random Forest: `feature_importances_` (redução média de impureza Gini/Entropia).
        - LightGBM: ganho total (`gain`, análogo ao MDI) e contagem de splits (`split`).
        Todas as colunas normalizadas para somar 1.
        """
        model_key = self.champion_key if model_key is None else model_key
        est = self.get_estimator(model_key)
        if isinstance(est, LGBMClassifier):
            gain = est.booster_.feature_importance(importance_type="gain").astype(float)
            split = est.booster_.feature_importance(importance_type="split").astype(float)
            df = pd.DataFrame(
                {"feature": self.feature_names, "importance_gain": gain / gain.sum(), "importance_split": split / split.sum()}
            )
            return df.sort_values("importance_gain", ascending=False).reset_index(drop=True)
        if hasattr(est, "feature_importances_"):
            imp = np.asarray(est.feature_importances_, dtype=float)
            df = pd.DataFrame({"feature": self.feature_names, "importance_mdi": imp / imp.sum()})
            return df.sort_values("importance_mdi", ascending=False).reset_index(drop=True)
        raise TypeError(f"'{model_key}' não expõe importâncias nativas de impureza/split.")

    def summary(self) -> pd.DataFrame:
        """Tabela de Validação + tempos, ordenada como MODEL_ORDER."""
        return self.val_metrics.join(self.timings, how="left")

    # --- Persistência ---------------------------------------------------------
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @staticmethod
    def load(path: str | Path) -> "ModelingArtifacts":
        # Compatibilidade: artefatos gravados por versões que serializavam a classe como
        # `__main__.ModelingArtifacts` (execução via `python -m src.models`).
        import __main__

        if not hasattr(__main__, "ModelingArtifacts"):
            setattr(__main__, "ModelingArtifacts", ModelingArtifacts)
        return joblib.load(path)


def select_champion(
    val_metrics: pd.DataFrame,
    *,
    metric: str = PRIMARY_SELECTION_METRIC,
    candidates: tuple[str, ...] = CHAMPION_CANDIDATES,
) -> str:
    """
    Seleção formal do Campeão: argmax da métrica primária **na Validação** entre os
    candidatos elegíveis (desempate: menor Log-Loss na Validação). Não recebe e não
    consulta nenhuma informação do Teste Independente.
    """
    pool = val_metrics.loc[list(candidates)]
    ranked = pool.sort_values([f"val_{metric}", "val_log_loss"], ascending=[False, True])
    return str(ranked.index[0])


def _assemble_pipeline(fitted_preprocessor: ColumnTransformer, fitted_model: BaseEstimator) -> Pipeline:
    """Monta `Pipeline(preprocessor -> model)` a partir de passos já ajustados no Treino."""
    return Pipeline(
        steps=[("preprocessor", copy.deepcopy(fitted_preprocessor)), ("model", fitted_model)]
    )


def run_modeling(
    splits: DataSplits | None = None,
    *,
    data_dir: str | Path = "data",
    random_state: int = RANDOM_SEED,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    save: bool = True,
    verbose: bool = True,
) -> ModelingArtifacts:
    """
    Executa a Seção 4 ponta a ponta:
    1. Ajusta o pré-processador em `X_train` e transforma Treino/Validação;
    2. Ajusta baselines e a CART irrestrita (referência de variância);
    3. Executa a busca oficial para L2, L1, CART, MLP, RF e GB (seleção na Validação);
    4. Seleciona o Campeão (apenas Validação) e **congela** a escolha;
    5. Só então transforma `X_test` e gera as probabilidades do Teste Independente;
    6. Salva artefatos (`outputs/models/modeling_artifacts.joblib`) e tabelas CSV.
    """
    splits = load_and_split_data(data_dir=data_dir, random_state=random_state) if splits is None else splits
    splits.assert_disjoint_indices()

    prep = build_preprocessor()
    X_tr = prep.fit_transform(splits.X_train)
    with warnings.catch_warnings():
        # Categorias raras ausentes no Treino viram vetor nulo (handle_unknown='ignore')
        warnings.filterwarnings("ignore", message="Found unknown categories")
        X_va = prep.transform(splits.X_val)
    y_tr, y_va = splits.y_train, splits.y_val
    feature_names = get_transformed_feature_names(prep)

    protocol = get_tuning_protocol()
    base = get_base_estimators(random_state)
    fitted: dict[str, BaseEstimator] = {}
    fit_infos: dict[str, dict[str, Any]] = {}
    search_tables: dict[str, pd.DataFrame] = {}
    best_params: dict[str, dict[str, Any]] = {}

    # 2. Modelos sem busca (baselines e CART irrestrita)
    for key in ("dummy_majority", "dummy_stratified", "cart_unrestricted"):
        est = clone(base[key])
        fit_infos[key] = fit_with_diagnostics(est, X_tr, y_tr)
        fitted[key] = est
        best_params[key] = {f"model__{k}": v for k, v in est.get_params().items() if k in ("strategy", "max_depth", "min_samples_leaf", "ccp_alpha")}

    # 3. Busca oficial na Validação
    for key in ("logistic_l2", "logistic_l1", "cart", "mlp", "random_forest", "gradient_boosting"):
        if verbose:
            print(f"[models] Tuning '{key}' ({protocol[key]['family']})...")
        res = tune_on_validation(key, X_tr, y_tr, X_va, y_va, protocol=protocol, random_state=random_state, verbose=verbose)
        fitted[key] = res.best_estimator
        fit_infos[key] = res.best_fit_info
        search_tables[key] = res.search_table
        best_params[key] = res.best_params

    # Métricas finais de Treino/Validação e tempos
    val_proba: dict[str, np.ndarray] = {}
    metric_rows, timing_rows = {}, {}
    for key in MODEL_ORDER:
        est = fitted[key]
        p_va, t_va = timed_proba(est, X_va)
        p_tr = positive_proba(est, X_tr)
        val_proba[key] = p_va
        m_va = compute_validation_metrics(y_va, p_va)
        m_tr = compute_validation_metrics(y_tr, p_tr)
        metric_rows[key] = {
            "modelo": MODEL_LABELS[key],
            "papel": MODEL_ROLES[key],
            **{f"train_{k}": v for k, v in m_tr.items()},
            **{f"val_{k}": v for k, v in m_va.items()},
            "gap_roc_auc": m_tr["roc_auc"] - m_va["roc_auc"],
        }
        timing_rows[key] = {
            "fit_time_s": fit_infos[key]["fit_time_s"],
            "predict_val_time_s": t_va,
            "predict_val_us_per_sample": 1e6 * t_va / len(y_va),
            "converged": fit_infos[key]["converged"],
            "n_iter": fit_infos[key]["n_iter"],
        }
    val_metrics = pd.DataFrame.from_dict(metric_rows, orient="index")
    timings = pd.DataFrame.from_dict(timing_rows, orient="index")

    # 4. Seleção do Campeão (somente Validação) — a partir daqui a escolha está congelada
    champion_key = select_champion(val_metrics)
    if verbose:
        print(f"[models] Modelo Campeão (Validação, {PRIMARY_SELECTION_METRIC}): {champion_key}")

    # 5. Probabilidades do Teste Independente (nenhuma decisão é tomada com elas aqui)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        X_te = prep.transform(splits.X_test)
    test_proba: dict[str, np.ndarray] = {}
    test_times: dict[str, float] = {}
    for key in MODEL_ORDER:
        test_proba[key], test_times[key] = timed_proba(fitted[key], X_te)
    timings["predict_test_time_s"] = pd.Series(test_times)

    pipelines = {key: _assemble_pipeline(prep, fitted[key]) for key in MODEL_ORDER}

    artifacts = ModelingArtifacts(
        pipelines=pipelines,
        val_proba=val_proba,
        test_proba=test_proba,
        y_val=np.asarray(y_va, dtype=int),
        y_test=np.asarray(splits.y_test, dtype=int),
        val_metrics=val_metrics,
        search_tables=search_tables,
        best_params=best_params,
        timings=timings,
        champion_key=champion_key,
        feature_names=feature_names,
        random_state=random_state,
        extra={"val_index": splits.X_val.index.to_numpy(), "test_index": splits.X_test.index.to_numpy()},
    )

    if save:
        save_modeling_outputs(artifacts, output_dir)
    return artifacts


def save_modeling_outputs(artifacts: ModelingArtifacts, output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> None:
    """Persiste artefatos (joblib), tabelas de busca/validação e probabilidades (CSV)."""
    out = Path(output_dir)
    (out / "tables").mkdir(parents=True, exist_ok=True)
    (out / "predictions").mkdir(parents=True, exist_ok=True)

    artifacts.save(out / "models" / "modeling_artifacts.joblib")
    artifacts.summary().to_csv(out / "tables" / "tab4_validacao_modelos.csv", float_format="%.6f")
    for key, table in artifacts.search_tables.items():
        table.to_csv(out / "tables" / f"tuning_{key}.csv", index=False, float_format="%.6f")
    pd.DataFrame(
        [{"model_key": k, **{p: _fmt_param(v) for p, v in params.items()}} for k, params in artifacts.best_params.items()]
    ).to_csv(out / "tables" / "best_params.csv", index=False)

    val_df = pd.DataFrame(artifacts.val_proba, index=artifacts.extra["val_index"])
    val_df.insert(0, "y_true", artifacts.y_val)
    val_df.to_csv(out / "predictions" / "proba_validacao.csv", index_label="row_id", float_format="%.8f")
    test_df = pd.DataFrame(artifacts.test_proba, index=artifacts.extra["test_index"])
    test_df.insert(0, "y_true", artifacts.y_test)
    test_df.to_csv(out / "predictions" / "proba_teste.csv", index_label="row_id", float_format="%.8f")


def load_modeling_artifacts(output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> ModelingArtifacts:
    """Ponto de entrada da Seção 5: carrega os artefatos salvos por `run_modeling`."""
    return ModelingArtifacts.load(Path(output_dir) / "models" / "modeling_artifacts.joblib")


if __name__ == "__main__":
    # Importa o próprio módulo pelo nome canônico para que o joblib serialize a classe
    # como `src.models.ModelingArtifacts` (e não `__main__.ModelingArtifacts`), permitindo
    # que `load_modeling_artifacts()` funcione em qualquer outro processo (Seção 5).
    import src.models as _models

    arts = _models.run_modeling()
    cols = ["modelo", "train_roc_auc", "val_roc_auc", "val_pr_auc", "val_f1", "val_brier_score", "val_log_loss", "fit_time_s"]
    print("=" * 96)
    print("SEÇÃO 4 — DESEMPENHO NA VALIDAÇÃO (modelos ajustados apenas no Treino)")
    print("=" * 96)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(arts.summary()[cols])
    print("-" * 96)
    print(f"Modelo Campeão (ROC-AUC na Validação): {arts.champion_key} -> {MODEL_LABELS[arts.champion_key]}")
    print("=" * 96)
