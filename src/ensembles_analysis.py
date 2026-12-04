"""Análise mecanística Viés-Variância e sensibilidade dos Ensembles (Seção 4).

Gera as evidências empíricas que confrontam a Hipótese Prévia da Seção 2.3:
1. Curvas de validação dos modelos base (C na Logística; profundidade na CART) e
   curvas de aprendizado (tamanho do Treino) — *underfitting* vs. *overfitting*;
2. Sensibilidade dos Ensembles ao número de árvores M, à profundidade máxima e à
   taxa de aprendizado η (Gradient Boosting);
3. Decomposição empírica Viés-Variância via *bootstrap* do Treino (perda quadrática);
4. Estimativa da correlação inter-árvores ρ da Random Forest em função de
   `max_features`, verificando Var(f̄_RF) = ρσ² + (1-ρ)σ²/M;
5. IC 95% *bootstrap* pareado de ΔROC-AUC na Validação (critérios de falseamento).

Todas as análises usam apenas Treino (ajuste) e Validação (pontuação).
O Teste Independente não é lido neste módulo.

Uso:
    python -m src.ensembles_analysis            # usa artefatos de `python -m src.models`
    python -m src.ensembles_analysis --quick    # versão reduzida (debug)
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.data import RANDOM_SEED
from src.models import (
    MODEL_LABELS,
    diagnose_logistic_solvers,
    ModelingArtifacts,
    get_base_estimators,
    load_modeling_artifacts,
    positive_proba,
    strip_prefix,
)
from src.preprocessing import DataSplits, build_preprocessor, load_and_split_data

FIG_DIR = Path("outputs/figures")
TAB_DIR = Path("outputs/tables")

# Cores fixas por entidade (validadas para daltonismo nas combinações usadas em cada painel)
COLORS: dict[str, str] = {
    "logistic_l2": "#257de0",
    "logistic_l1": "#666666",
    "cart_unrestricted": "#f47230",
    "cart": "#6a4ce2",
    "random_forest": "#ec4647",
    "gradient_boosting": "#00b894",
}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e6e6e6"


# ---------------------------------------------------------------------------
# Preparação (pré-processador ajustado apenas no Treino)
# ---------------------------------------------------------------------------
def prepare_matrices(splits: DataSplits) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Ajusta o `ColumnTransformer` em `X_train` e transforma Treino e Validação."""
    prep = build_preprocessor()
    X_tr = prep.fit_transform(splits.X_train).astype(np.float32)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        X_va = prep.transform(splits.X_val).astype(np.float32)
    return X_tr, np.asarray(splits.y_train), X_va, np.asarray(splits.y_val)


def tuned_estimator(artifacts: ModelingArtifacts, key: str, **overrides: Any) -> BaseEstimator:
    """Clona o estimador base com os hiperparâmetros vencedores (+ sobrescritas)."""
    params = strip_prefix(artifacts.best_params[key])
    params.update(overrides)
    if key == "gradient_boosting" and "max_depth" in overrides and "num_leaves" not in overrides:
        params["num_leaves"] = int(2 ** overrides["max_depth"])
    return clone(get_base_estimators()[key]).set_params(**params)


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


# ---------------------------------------------------------------------------
# 1. Curvas de validação e de aprendizado dos modelos base
# ---------------------------------------------------------------------------
def logistic_validation_curve(X_tr, y_tr, X_va, y_va, Cs=None) -> pd.DataFrame:
    """ROC-AUC de Treino e Validação da Logística L2/L1 ao longo de C = 1/λ."""
    Cs = np.logspace(-4, 2, 13) if Cs is None else Cs
    rows = []
    for penalty, solver, l1_ratio in (("L2", "lbfgs", 0.0), ("L1", "liblinear", 1.0)):
        for C in Cs:
            est = LogisticRegression(C=C, l1_ratio=l1_ratio, solver=solver, max_iter=1000, random_state=RANDOM_SEED)
            est.fit(X_tr, y_tr)
            rows.append(
                {
                    "penalty": penalty,
                    "C": float(C),
                    "train_roc_auc": _auc(y_tr, positive_proba(est, X_tr)),
                    "val_roc_auc": _auc(y_va, positive_proba(est, X_va)),
                    "n_nonzero_coef": int(np.sum(np.abs(est.coef_) > 1e-8)),
                }
            )
    return pd.DataFrame(rows)


def cart_validation_curve(X_tr, y_tr, X_va, y_va, artifacts: ModelingArtifacts, depths=None) -> pd.DataFrame:
    """
    ROC-AUC de Treino e Validação da CART em função de `max_depth`, em dois regimes:
    irrestrito (`min_samples_leaf=1`, `ccp_alpha=0`) e podado (regularização vencedora).
    """
    depths = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, None] if depths is None else depths
    pruned = strip_prefix(artifacts.best_params["cart"])
    regimes = {
        "irrestrita": {"min_samples_leaf": 1, "ccp_alpha": 0.0, "criterion": "gini"},
        "podada": {k: pruned[k] for k in ("min_samples_leaf", "ccp_alpha", "criterion")},
    }
    rows = []
    for regime, params in regimes.items():
        for d in depths:
            est = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_SEED, **params).fit(X_tr, y_tr)
            rows.append(
                {
                    "regime": regime,
                    "max_depth": "None" if d is None else d,
                    "depth_real": int(est.get_depth()),
                    "n_leaves": int(est.get_n_leaves()),
                    "train_roc_auc": _auc(y_tr, positive_proba(est, X_tr)),
                    "val_roc_auc": _auc(y_va, positive_proba(est, X_va)),
                }
            )
    return pd.DataFrame(rows)


def learning_curves(X_tr, y_tr, X_va, y_va, artifacts: ModelingArtifacts, fractions=None, keys=None) -> pd.DataFrame:
    """Curvas de aprendizado (subamostras estratificadas do Treino; Validação fixa)."""
    fractions = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0] if fractions is None else fractions
    keys = ("logistic_l2", "cart_unrestricted", "cart", "gradient_boosting") if keys is None else keys
    rows = []
    for frac in fractions:
        if frac < 1.0:
            idx, _ = train_test_split(np.arange(len(y_tr)), train_size=frac, stratify=y_tr, random_state=RANDOM_SEED)
        else:
            idx = np.arange(len(y_tr))
        for key in keys:
            est = clone(get_base_estimators()[key]) if key == "cart_unrestricted" else tuned_estimator(artifacts, key)
            est.fit(X_tr[idx], y_tr[idx])
            rows.append(
                {
                    "model_key": key,
                    "fraction": frac,
                    "n_train": len(idx),
                    "train_roc_auc": _auc(y_tr[idx], positive_proba(est, X_tr[idx])),
                    "val_roc_auc": _auc(y_va, positive_proba(est, X_va)),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Sensibilidade dos Ensembles: M, max_depth e η
# ---------------------------------------------------------------------------
def rf_n_trees_curve(X_tr, y_tr, X_va, y_va, artifacts: ModelingArtifacts, M_max: int = 500, grid=None) -> pd.DataFrame:
    """
    ROC-AUC da RF (configuração vencedora) em função de M, a partir de uma única floresta
    de `M_max` árvores: f̄_M(x) = (1/M) Σ_{m≤M} T_m(x) (média cumulativa das árvores).
    """
    grid = [1, 2, 3, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 400, 500] if grid is None else grid
    rf = tuned_estimator(artifacts, "random_forest", n_estimators=M_max).fit(X_tr, y_tr)
    cum_va = np.cumsum([t.predict_proba(X_va)[:, 1] for t in rf.estimators_], axis=0)
    cum_tr = np.cumsum([t.predict_proba(X_tr)[:, 1] for t in rf.estimators_], axis=0)
    single_va = [_auc(y_va, t.predict_proba(X_va)[:, 1]) for t in rf.estimators_[:50]]
    rows = [
        {
            "M": M,
            "train_roc_auc": _auc(y_tr, cum_tr[M - 1] / M),
            "val_roc_auc": _auc(y_va, cum_va[M - 1] / M),
        }
        for M in grid
        if M <= M_max
    ]
    df = pd.DataFrame(rows)
    df.attrs["single_tree_val_auc_mean"] = float(np.mean(single_va))
    df.attrs["single_tree_val_auc_std"] = float(np.std(single_va))
    return df


def gb_n_trees_eta_curve(X_tr, y_tr, X_va, y_va, artifacts: ModelingArtifacts, etas=(0.02, 0.05, 0.1, 0.3), M_max: int = 1000, grid=None) -> pd.DataFrame:
    """
    ROC-AUC do LightGBM (profundidade e regularização vencedoras) em função de M para
    várias taxas η, via predição estagiada `predict_proba(X, num_iteration=m)`.
    η = 0,3 fica fora do protocolo (η ≤ 0,1) e serve como contraste de instabilidade.
    """
    grid = [10, 25, 50, 75, 100, 150, 200, 300, 400, 500, 650, 800, 1000] if grid is None else grid
    rows = []
    for eta in etas:
        gb = tuned_estimator(artifacts, "gradient_boosting", n_estimators=M_max, learning_rate=eta).fit(X_tr, y_tr)
        for M in [m for m in grid if m <= M_max]:
            rows.append(
                {
                    "learning_rate": eta,
                    "M": M,
                    "train_roc_auc": _auc(y_tr, gb.predict_proba(X_tr, num_iteration=M)[:, 1]),
                    "val_roc_auc": _auc(y_va, gb.predict_proba(X_va, num_iteration=M)[:, 1]),
                }
            )
    return pd.DataFrame(rows)


def ensemble_depth_curve(X_tr, y_tr, X_va, y_va, artifacts: ModelingArtifacts, rf_depths=None, gb_depths=None, rf_trees: int = 200) -> pd.DataFrame:
    """Sensibilidade de RF e GB à profundidade máxima das árvores (demais hiperparâmetros vencedores)."""
    rf_depths = [2, 4, 6, 8, 10, 12, 16, 20, None] if rf_depths is None else rf_depths
    gb_depths = [1, 2, 3, 4, 5, 6, 8, 10] if gb_depths is None else gb_depths
    rows = []
    for d in rf_depths:
        est = tuned_estimator(artifacts, "random_forest", max_depth=d, n_estimators=rf_trees).fit(X_tr, y_tr)
        rows.append({"model_key": "random_forest", "max_depth": "None" if d is None else d,
                     "train_roc_auc": _auc(y_tr, positive_proba(est, X_tr)), "val_roc_auc": _auc(y_va, positive_proba(est, X_va))})
    for d in gb_depths:
        est = tuned_estimator(artifacts, "gradient_boosting", max_depth=d).fit(X_tr, y_tr)
        rows.append({"model_key": "gradient_boosting", "max_depth": d,
                     "train_roc_auc": _auc(y_tr, positive_proba(est, X_tr)), "val_roc_auc": _auc(y_va, positive_proba(est, X_va))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 3. Decomposição empírica Viés-Variância (réplicas do Treino)
# ---------------------------------------------------------------------------
SUBSAMPLE_FRACTION: float = 1.0 - np.exp(-1.0)  # ≈ 0,632 = fração esperada de pacientes únicos num bootstrap


def replicate_indices(n: int, n_rep: int, seed: int, frac: float = SUBSAMPLE_FRACTION) -> list[np.ndarray]:
    """
    Réplicas D_b do Treino por **subamostragem sem reposição** (m = 0,632·n).

    Evita-se o bootstrap com reposição porque pacientes duplicados contaminam a
    validação interna do `early_stopping` do MLP (a mesma linha cai no ajuste e no
    critério de parada), inflando artificialmente sua variância. Com m fixo, todos os
    modelos são comparados sob o mesmo tamanho amostral efetivo.
    """
    rng = np.random.default_rng(seed)
    m = int(round(frac * n))
    return [np.sort(rng.choice(n, size=m, replace=False)) for _ in range(n_rep)]


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
def bias_variance_bootstrap(X_tr, y_tr, X_va, y_va, artifacts: ModelingArtifacts, keys=None, n_boot: int = 10, verbose: bool = True) -> pd.DataFrame:
    """
    Para cada modelo, reajusta-o em B réplicas D_b do Treino (subamostras de 63,2%) e prediz a
    Validação. Sob perda quadrática (Brier), para cada x_i com rótulo y_i:

        E_D[(y_i - f̂_D(x_i))²] = (y_i - f̄(x_i))²  +  Var_D[f̂_D(x_i)],

    onde f̄ = média das B predições. O 1º termo é Viés² + Ruído Irredutível (inseparáveis
    sem f*), o 2º é a Variância da Eq. (vies_variancia). A identidade é exata com a
    variância amostral `ddof=0`. Médias sobre a Validação.
    """
    keys = ("logistic_l2", "logistic_l1", "cart_unrestricted", "cart", "mlp", "random_forest", "gradient_boosting") if keys is None else keys
    boot_idx = replicate_indices(len(y_tr), n_boot, seed=RANDOM_SEED)
    rows = []
    for key in keys:
        t0 = time.perf_counter()
        preds = np.empty((n_boot, len(y_va)), dtype=float)
        for b, idx in enumerate(boot_idx):
            est = clone(get_base_estimators()[key]) if key == "cart_unrestricted" else tuned_estimator(artifacts, key)
            if "random_state" in est.get_params():
                est.set_params(random_state=RANDOM_SEED + b)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(X_tr[idx], y_tr[idx])
            preds[b] = positive_proba(est, X_va)
        f_bar = preds.mean(axis=0)
        bias_noise = float(np.mean((y_va - f_bar) ** 2))
        variance = float(np.mean(preds.var(axis=0, ddof=0)))
        expected = float(np.mean((preds - y_va[None, :]) ** 2))
        aucs = [_auc(y_va, p) for p in preds]
        rows.append(
            {
                "model_key": key,
                "modelo": MODEL_LABELS[key],
                "expected_brier": expected,
                "bias2_plus_noise": bias_noise,
                "variance": variance,
                "variance_share": variance / expected,
                # Correção de B finito: E[(y - f̄_B)²] = Viés² + Ruído + σ²/B. As versões
                # "unbiased" removem σ²/B do 1º termo e o devolvem à variância (soma preservada).
                "bias2_plus_noise_unbiased": bias_noise - variance / (n_boot - 1),
                "variance_unbiased": variance * n_boot / (n_boot - 1),
                "auc_mean": float(np.mean(aucs)),
                "auc_std": float(np.std(aucs, ddof=1)),
                "auc_of_mean_prediction": _auc(y_va, f_bar),
                "n_boot": n_boot,
            }
        )
        if verbose:
            print(f"  [bias-var] {key:<18} E[Brier]={expected:.4f} viés²+ruído={bias_noise:.4f} var={variance:.5f} ({time.perf_counter() - t0:.0f}s)")
    return pd.DataFrame(rows)


def rf_correlation_study(X_tr, y_tr, X_va, y_va, artifacts: ModelingArtifacts, max_features_list=("sqrt", 0.1, 0.3, 0.5, 1.0), n_boot: int = 8, n_trees: int = 100, verbose: bool = True) -> pd.DataFrame:
    """
    Estima σ², Var(f̄_RF) e ρ da Random Forest em função de `max_features`.

    Para B réplicas D_b do Treino (subamostras de 63,2%), ajusta uma RF de M árvores e coleta as
    predições individuais T_{b,m}(x) na Validação:
      - σ²(x)        = Var_{b,m}[T_{b,m}(x)]                (variância de uma árvore isolada)
      - Var(f̄)(x)    = Var_b[(1/M) Σ_m T_{b,m}(x)]          (variância da floresta)
      - ρ resolvido de Var(f̄) = ρσ² + (1-ρ)σ²/M  →  ρ = (Var(f̄)/σ² - 1/M) / (1 - 1/M)
    Os valores são médias sobre os pontos da Validação; variâncias com `ddof=1`
    (não enviesadas para B pequeno).
    """
    boot_idx = replicate_indices(len(y_tr), n_boot, seed=RANDOM_SEED + 1)
    rows = []
    for mf in max_features_list:
        t0 = time.perf_counter()
        T = np.empty((n_boot, n_trees, len(y_va)), dtype=np.float32)
        forest_auc = []
        for b, idx in enumerate(boot_idx):
            rf = tuned_estimator(artifacts, "random_forest", max_features=mf, n_estimators=n_trees, random_state=RANDOM_SEED + b)
            rf.fit(X_tr[idx], y_tr[idx])
            T[b] = np.stack([t.predict_proba(X_va)[:, 1] for t in rf.estimators_])
            forest_auc.append(_auc(y_va, T[b].mean(axis=0)))
        sigma2 = float(np.mean(T.reshape(-1, len(y_va)).var(axis=0, ddof=1)))
        var_forest = float(np.mean(T.mean(axis=1).var(axis=0, ddof=1)))
        rho = (var_forest / sigma2 - 1.0 / n_trees) / (1.0 - 1.0 / n_trees)
        rows.append(
            {
                "max_features": str(mf),
                "n_features_split": _n_features(mf, X_tr.shape[1]),
                "sigma2_single_tree": sigma2,
                "var_forest": var_forest,
                "rho": rho,
                "rho_sigma2": rho * sigma2,
                "residual_term": (1 - rho) * sigma2 / n_trees,
                "variance_reduction_factor": var_forest / sigma2,
                "val_roc_auc_mean": float(np.mean(forest_auc)),
                "val_roc_auc_std": float(np.std(forest_auc, ddof=1)),
                "M": n_trees,
                "n_boot": n_boot,
            }
        )
        if verbose:
            print(f"  [rho] max_features={mf!s:<5} σ²={sigma2:.4f} Var(f̄)={var_forest:.5f} ρ={rho:.3f} AUC={np.mean(forest_auc):.4f} ({time.perf_counter() - t0:.0f}s)")
    return pd.DataFrame(rows)


def _n_features(mf: Any, p: int) -> int:
    if mf == "sqrt":
        return max(1, int(np.sqrt(p)))
    if isinstance(mf, float):
        return max(1, int(mf * p))
    return int(mf)


# ---------------------------------------------------------------------------
# 4. IC bootstrap pareado de ΔROC-AUC (Validação)
# ---------------------------------------------------------------------------
def paired_bootstrap_auc(y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, n_boot: int = 2000, seed: int = RANDOM_SEED) -> dict[str, float]:
    """IC 95% percentil de ΔAUC = AUC(a) - AUC(b), reamostrando pacientes com reposição."""
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx])
    obs = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"delta_auc": float(obs), "ci_low": float(lo), "ci_high": float(hi), "p_le_0": float(np.mean(diffs <= 0))}


def falsification_tests(artifacts: ModelingArtifacts, n_boot: int = 2000) -> pd.DataFrame:
    """Comparações pareadas na Validação que operacionalizam os Cenários A e B da Seção 2.3."""
    pairs = [
        ("gradient_boosting", "random_forest", "Cenário B (GB vs. RF)"),
        ("gradient_boosting", "logistic_l2", "Cenário A (GB vs. L2)"),
        ("gradient_boosting", "logistic_l1", "Cenário A (GB vs. L1)"),
        ("random_forest", "logistic_l2", "Cenário A (RF vs. L2)"),
        ("random_forest", "logistic_l1", "Cenário A (RF vs. L1)"),
        ("gradient_boosting", "mlp", "Ensemble vs. melhor base (GB vs. MLP)"),
        ("random_forest", "mlp", "Ensemble vs. melhor base (RF vs. MLP)"),
        ("random_forest", "cart", "Bagging vs. árvore única (RF vs. CART podada)"),
        ("mlp", "logistic_l2", "Não-linearidade (MLP vs. L2)"),
    ]
    rows = []
    for a, b, label in pairs:
        r = paired_bootstrap_auc(artifacts.y_val, artifacts.val_proba[a], artifacts.val_proba[b], n_boot=n_boot)
        rows.append({"comparacao": label, "modelo_a": a, "modelo_b": b, **r, "significativo_95": bool(r["ci_low"] > 0 or r["ci_high"] < 0)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Figuras
# ---------------------------------------------------------------------------
def _style(ax, title: str, xlabel: str, ylabel: str = "ROC-AUC") -> None:
    ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold")
    ax.set_xlabel(xlabel, fontsize=9, color=INK_2)
    ax.set_ylabel(ylabel, fontsize=9, color=INK_2)
    ax.tick_params(labelsize=8, colors=INK_2, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bdbdbd")


def _is_unbounded(v: Any) -> bool:
    """`max_depth=None` aparece como "None" em memória e como NaN após ler o CSV do cache."""
    return v is None or (isinstance(v, str) and v == "None") or (isinstance(v, float) and np.isnan(v))


def _train_val(ax, x, tr, va, color, label, marker="o"):
    ax.plot(x, va, color=color, lw=2, marker=marker, ms=4, label=f"{label} — validação")
    ax.plot(x, tr, color=color, lw=1.4, ls="--", alpha=0.85, label=f"{label} — treino")


def make_figure2(res: dict[str, pd.DataFrame], artifacts: ModelingArtifacts, path: Path) -> Path:
    """Figura 2 (2×3): curvas de validação/aprendizado dos modelos base e sensibilidade dos Ensembles."""
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.6))

    # (a) Logística: C
    ax = axes[0, 0]
    lc = res["logistic_curve"]
    for pen, key in (("L2", "logistic_l2"), ("L1", "logistic_l1")):
        d = lc[lc.penalty == pen]
        _train_val(ax, d.C, d.train_roc_auc, d.val_roc_auc, COLORS[key], f"Logística {pen}", marker="o" if pen == "L2" else "s")
    ax.set_xscale("log")
    _style(ax, "(a) Logística: viés de aproximação", r"$C = 1/\lambda$ (escala log)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    # (b) CART: profundidade
    ax = axes[0, 1]
    cc = res["cart_curve"]
    for regime, key in (("irrestrita", "cart_unrestricted"), ("podada", "cart")):
        d = cc[cc.regime == regime]
        x = np.arange(len(d))
        _train_val(ax, x, d.train_roc_auc, d.val_roc_auc, COLORS[key], f"CART {regime}")
        ax.set_xticks(x, [r"$\infty$" if _is_unbounded(v) else str(int(float(v))) for v in d.max_depth], fontsize=7.5)
    _style(ax, "(b) CART: variância cresce com a profundidade", "max_depth")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    # (c) Curvas de aprendizado
    ax = axes[0, 2]
    lrn = res["learning_curves"]
    names = {"logistic_l2": "Logística L2", "cart_unrestricted": "CART irrestrita", "gradient_boosting": "Gradient Boosting"}
    for key, name in names.items():
        d = lrn[lrn.model_key == key]
        _train_val(ax, d.n_train, d.train_roc_auc, d.val_roc_auc, COLORS[key], name)
    ax.set_xscale("log")
    ticks = sorted(lrn.n_train.unique())
    ax.set_xticks(ticks, [f"{t / 1000:.1f}k" for t in ticks], fontsize=7.5)
    ax.minorticks_off()
    _style(ax, "(c) Curvas de aprendizado", "Pacientes no Treino (escala log)")
    ax.legend(fontsize=7, frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.62))

    # (d) Número de árvores M
    ax = axes[1, 0]
    rf = res["rf_trees"]
    gb = res["gb_eta"]
    best_eta = float(strip_prefix(artifacts.best_params["gradient_boosting"])["learning_rate"])
    gbb = gb[np.isclose(gb.learning_rate, best_eta)]
    ax.plot(rf.M, rf.val_roc_auc, color=COLORS["random_forest"], lw=2, marker="o", ms=4, label="Random Forest — validação")
    ax.plot(gbb.M, gbb.val_roc_auc, color=COLORS["gradient_boosting"], lw=2, marker="s", ms=4, label=f"Gradient Boosting ($\\eta$={best_eta:g}) — validação")
    cart_val = artifacts.val_metrics.loc["cart", "val_roc_auc"]
    ax.axhline(cart_val, color=COLORS["cart"], lw=1.2, ls=":", label=f"CART podada ({cart_val:.3f})")
    ax.set_xscale("log")
    _style(ax, "(d) Sensibilidade ao número de árvores $M$", "$M$ (escala log)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    # (e) Profundidade máxima
    ax = axes[1, 1]
    dc = res["depth_curve"]
    for key, name, mk in (("random_forest", "Random Forest", "o"), ("gradient_boosting", "Gradient Boosting", "s")):
        d = dc[dc.model_key == key]
        x = [30 if _is_unbounded(v) else int(float(v)) for v in d.max_depth]
        _train_val(ax, x, d.train_roc_auc, d.val_roc_auc, COLORS[key], name, marker=mk)
    ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 16, 20, 30], ["1", "2", "4", "6", "8", "10", "12", "16", "20", r"$\infty$"], fontsize=7.5)
    _style(ax, "(e) Sensibilidade à profundidade máxima", "max_depth")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    # (f) Taxa de aprendizado η (rampa sequencial de um único matiz)
    ax = axes[1, 2]
    etas = sorted(gb.learning_rate.unique())
    ramp = ["#9fe3d2", "#4fcbb0", "#00a888", "#00664f"]
    for eta, col in zip(etas, ramp[-len(etas):]):
        d = gb[np.isclose(gb.learning_rate, eta)]
        lab = f"$\\eta$ = {eta:g}" + (" (fora do protocolo)" if eta > 0.1 else "")
        ax.plot(d.M, d.val_roc_auc, color=col, lw=2, marker="o", ms=3.5, label=lab)
    ax.set_xscale("log")
    _style(ax, r"(f) Gradient Boosting: $M \times \eta$ (validação)", "$M$ (escala log)")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    fig.tight_layout(h_pad=2.2, w_pad=1.6)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def make_figure2b(res: dict[str, pd.DataFrame], path: Path) -> Path:
    """Figura 2b (1×2): decomposição Viés-Variância por bootstrap e componentes de Var(f̄_RF)."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1.45, 1]})

    # (a) Decomposição: barras horizontais empilhadas, com 2px de espaço entre segmentos
    ax = axes[0]
    bv = res["bias_variance"].iloc[::-1].reset_index(drop=True)
    labels = [MODEL_LABELS[k].replace("$L_2$", "L2").replace("$L_1$", "L1") for k in bv.model_key]
    y = np.arange(len(bv))
    floor = 0.0
    ax.barh(y, bv.bias2_plus_noise_unbiased - floor, left=floor, height=0.62, color="#c9c9c9", edgecolor="white", linewidth=1.5, label="Viés² + Ruído")
    ax.barh(y, bv.variance_unbiased, left=bv.bias2_plus_noise_unbiased, height=0.62, color="#3d3d3d", edgecolor="white", linewidth=1.5, label="Variância  Var$_\\mathcal{D}[\\hat{f}]$")
    for yi, r in zip(y, bv.itertuples()):
        ax.text(r.expected_brier + 0.0015, yi, f"viés²+ruído = {r.bias2_plus_noise_unbiased:.4f} | var = {r.variance_unbiased:.4f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(y, labels, fontsize=8.5)
    lo = float(bv.bias2_plus_noise_unbiased.min()) - 0.01
    ax.set_xlim(lo, float(bv.expected_brier.max()) + 0.075)
    _style(ax, "(a) Decomposição do Brier esperado (B réplicas do Treino)", r"$\mathbb{E}_\mathcal{D}[(y-\hat{f}_\mathcal{D})^2]$ na Validação  (eixo truncado)", "")
    ax.grid(axis="y", visible=False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    # (b) Var(f̄_RF) = ρσ² + (1-ρ)σ²/M por max_features
    ax = axes[1]
    rc = res["rf_rho"]
    x = np.arange(len(rc))
    ax.bar(x, rc.rho_sigma2, width=0.6, color="#3d3d3d", edgecolor="white", linewidth=1.5, label=r"$\rho\sigma^2$ (termo correlacionado)")
    ax.bar(x, rc.residual_term, bottom=rc.rho_sigma2, width=0.6, color="#c9c9c9", edgecolor="white", linewidth=1.5, label=r"$(1-\rho)\sigma^2/M$")
    for xi, r in zip(x, rc.itertuples()):
        ax.text(xi, r.var_forest * 1.03, f"$\\rho$={r.rho:.3f}\n$\\sigma^2$={r.sigma2_single_tree:.3f}\nAUC={r.val_roc_auc_mean:.3f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, [f"{mf}\n({n} attr.)" for mf, n in zip(rc.max_features, rc.n_features_split)], fontsize=7.5)
    ax.set_ylim(0, float(rc.var_forest.max()) * 1.45)
    _style(ax, r"(b) RF: $\mathrm{Var}(\bar{f}_{RF})=\rho\sigma^2+\frac{1-\rho}{M}\sigma^2$", "max_features", r"Var($\bar{f}_{RF}$) média na Validação")
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    fig.tight_layout(w_pad=2.0)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Orquestração
# ---------------------------------------------------------------------------
def run_analysis(artifacts: ModelingArtifacts | None = None, splits: DataSplits | None = None, *, quick: bool = False, cache: bool = True, verbose: bool = True) -> dict[str, pd.DataFrame]:
    """Executa todas as análises, salva CSVs em `outputs/tables/` e figuras em `outputs/figures/`."""
    artifacts = load_modeling_artifacts() if artifacts is None else artifacts
    splits = load_and_split_data() if splits is None else splits
    X_tr, y_tr, X_va, y_va = prepare_matrices(splits)
    tab_dir = TAB_DIR / "quick" if quick else TAB_DIR
    fig_dir = FIG_DIR / "quick" if quick else FIG_DIR
    tab_dir.mkdir(parents=True, exist_ok=True)

    best_C = float(strip_prefix(artifacts.best_params["logistic_l1"])["C"])
    steps = {
        "logistic_solvers": lambda: diagnose_logistic_solvers(X_tr, y_tr, X_va, y_va, C=best_C, include_saga=not quick),
        "logistic_curve": lambda: logistic_validation_curve(X_tr, y_tr, X_va, y_va, Cs=np.logspace(-4, 2, 7) if quick else None),
        "cart_curve": lambda: cart_validation_curve(X_tr, y_tr, X_va, y_va, artifacts),
        "learning_curves": lambda: learning_curves(X_tr, y_tr, X_va, y_va, artifacts, fractions=[0.1, 0.5, 1.0] if quick else None),
        "rf_trees": lambda: rf_n_trees_curve(X_tr, y_tr, X_va, y_va, artifacts, M_max=100 if quick else 500),
        "gb_eta": lambda: gb_n_trees_eta_curve(X_tr, y_tr, X_va, y_va, artifacts, M_max=300 if quick else 1000),
        "depth_curve": lambda: ensemble_depth_curve(X_tr, y_tr, X_va, y_va, artifacts, rf_trees=50 if quick else 200),
        "bias_variance": lambda: bias_variance_bootstrap(X_tr, y_tr, X_va, y_va, artifacts, n_boot=3 if quick else 10, verbose=verbose),
        "rf_rho": lambda: rf_correlation_study(X_tr, y_tr, X_va, y_va, artifacts, n_boot=3 if quick else 8, n_trees=30 if quick else 100, verbose=verbose),
        "falsification": lambda: falsification_tests(artifacts, n_boot=300 if quick else 2000),
    }
    results: dict[str, pd.DataFrame] = {}
    meta: dict[str, Any] = {}
    for name, fn in steps.items():
        out_csv = tab_dir / f"analysis_{name}.csv"
        if cache and not quick and out_csv.exists():
            results[name] = pd.read_csv(out_csv)
            if verbose:
                print(f"[analysis] {name}: carregado do cache ({out_csv})")
            continue
        t0 = time.perf_counter()
        if verbose:
            print(f"[analysis] {name}...")
        df = fn()
        results[name] = df
        meta.update({f"{name}.{k}": v for k, v in df.attrs.items()})
        df.to_csv(out_csv, index=False, float_format="%.6f")
        if verbose:
            print(f"[analysis] {name} concluído em {time.perf_counter() - t0:.0f}s")

    if meta:
        meta_path = tab_dir / "analysis_meta.json"
        old = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        old.update(meta)
        meta_path.write_text(json.dumps(old, indent=2))

    make_figure2(results, artifacts, fig_dir / "fig2_curvas_validacao_ensembles.png")
    make_figure2b(results, fig_dir / "fig2b_decomposicao_vies_variancia.png")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="versão reduzida para depuração (grava em outputs/*/quick/)")
    parser.add_argument("--no-cache", action="store_true", help="recalcula todas as análises")
    args = parser.parse_args()
    res = run_analysis(quick=args.quick, cache=not args.no_cache)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(res["bias_variance"])
        print(res["rf_rho"])
        print(res["falsification"])
