"""Avaliação final no Teste Independente, Calibração, Risco de Bayes e Interpretabilidade (Seção 5).

Consome o contrato `ModelingArtifacts` da Seção 4 (`src/models.py`) e produz:
1. Tabela comparativa no Teste (ROC-AUC, PR-AUC, F1, Brier, Log-Loss) com IC 95% por
   *bootstrap* pareado e veredito final dos Cenários de Falseamento A e B (Seção 2.3);
2. Calibração pós-hoc do Campeão (Platt e Isotônica) **ajustada na Validação**, com
   Brier/ECE antes e depois medidos no Teste;
3. Decisão sob Risco de Bayes com custos efetivos que incorporam a eficácia da
   intervenção preventiva, τ* teórico/empírico escolhido na Validação e custo
   hospitalar esperado no Teste frente a τ = 0,50 e às políticas triviais;
4. Interpretabilidade pós-ajuste: MDI vs. MDA (permutação no Teste), PDPs e contraste
   com os coeficientes padronizados β da Regressão Logística.

Regra anti-leakage: toda escolha (calibrador, τ*) usa apenas a Validação. O Teste só é
usado para **medir** o que já foi decidido.

Uso: `python -m src.evaluation` (requer `python -m src.models` executado antes).
"""

from __future__ import annotations

import argparse
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold

from src.data import RANDOM_SEED
from src.models import MODEL_LABELS, MODEL_ORDER, ModelingArtifacts, load_modeling_artifacts
from src.preprocessing import DataSplits, load_and_split_data

FIG_DIR = Path("outputs/figures")
TAB_DIR = Path("outputs/tables")

# Cores por entidade (mesmas da Seção 4; combinação do painel ROC/PR validada para daltonismo)
COLORS = {
    "logistic_l2": "#257de0",
    "mlp": "#f2a600",
    "random_forest": "#ec4647",
    "gradient_boosting": "#00b894",
}
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
CURVE_MODELS = ("logistic_l2", "mlp", "random_forest", "gradient_boosting")


# ---------------------------------------------------------------------------
# 0. Matriz de custos operacionais (Seção 1, Eq. risco_bayes) com eficácia da intervenção
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CostModel:
    """
    Custos por paciente (R$) da política "sinalizar se p̂(x) ≥ τ".

    - Intervenção preventiva (acompanhamento pós-alta): `c_int` (Seção 1: R$ 250–500).
    - Readmissão: `c_readm` (Seção 1: R$ 5.000–15.000).
    - Eficácia `efficacy` = redução relativa do risco de readmissão quando há intervenção.
      Valor central 0,18: RR combinado 0,82 (IC 95% 0,73–0,91) em 42 ensaios
      randomizados (Leppin et al., JAMA Intern Med 2014) → faixa 0,09–0,27.

    Custos por célula: TN = 0; FP = c_int; FN = c_readm; TP = c_int + (1 - e)·c_readm.
    Subtraindo a constante π·[(1 - e)·c_readm + c_int], o custo esperado é exatamente a
    Eq. (risco_bayes) com custos **efetivos**:
        C_FP = c_int    e    C_FN^ef = e·c_readm - c_int,
    donde τ* = C_FP / (C_FP + C_FN^ef) = c_int / (e·c_readm).
    """

    c_int: float = 375.0
    c_readm: float = 10_000.0
    efficacy: float = 0.18

    @property
    def c_fp(self) -> float:
        return self.c_int

    @property
    def c_fn_eff(self) -> float:
        return self.efficacy * self.c_readm - self.c_int

    @property
    def tau_star(self) -> float:
        """Limiar de Bayes para probabilidades calibradas (pode exceder 1: nunca intervir)."""
        return self.c_int / (self.efficacy * self.c_readm)

    def cell_costs(self) -> dict[str, float]:
        return {
            "TN": 0.0,
            "FP": self.c_int,
            "FN": self.c_readm,
            "TP": self.c_int + (1.0 - self.efficacy) * self.c_readm,
        }

    def expected_cost(self, y: np.ndarray, flag: np.ndarray) -> float:
        """Custo hospitalar médio por paciente (R$) da política `flag` (bool)."""
        y = np.asarray(y, dtype=bool)
        flag = np.asarray(flag, dtype=bool)
        c = self.cell_costs()
        total = (
            c["TP"] * np.sum(flag & y)
            + c["FN"] * np.sum(~flag & y)
            + c["FP"] * np.sum(flag & ~y)
        )
        return float(total / len(y))

    def bayes_risk(self, y: np.ndarray, flag: np.ndarray) -> float:
        """Risco de Bayes da Eq. (risco_bayes) com custos efetivos (parte evitável do custo)."""
        y = np.asarray(y, dtype=bool)
        flag = np.asarray(flag, dtype=bool)
        pi = y.mean()
        fnr = np.sum(~flag & y) / max(np.sum(y), 1)
        fpr = np.sum(flag & ~y) / max(np.sum(~y), 1)
        return float(pi * self.c_fn_eff * fnr + (1 - pi) * self.c_fp * fpr)


# ---------------------------------------------------------------------------
# 1. Avaliação no Teste com IC 95% por bootstrap pareado
# ---------------------------------------------------------------------------
METRICS = ("roc_auc", "pr_auc", "f1", "brier_score", "log_loss")


def _metrics(y: np.ndarray, p: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "f1": f1_score(y, (p >= threshold).astype(int), zero_division=0),
        "brier_score": brier_score_loss(y, p),
        "log_loss": log_loss(y, p, labels=[0, 1]),
    }


def bootstrap_indices(n: int, n_boot: int = 2000, seed: int = RANDOM_SEED) -> np.ndarray:
    """Matriz (n_boot × n) de reamostras de pacientes, compartilhada por todos os modelos."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n), dtype=np.int32)


def test_metrics_with_ci(
    y: np.ndarray, probas: dict[str, np.ndarray], idx: np.ndarray, keys=MODEL_ORDER, verbose: bool = True
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Métricas pontuais + IC 95% percentil; devolve também as réplicas (para testes pareados)."""
    reps: dict[str, np.ndarray] = {}
    rows = []
    for key in keys:
        t0 = time.perf_counter()
        p = probas[key]
        point = _metrics(y, p)
        R = np.empty((len(idx), len(METRICS)))
        for b, ii in enumerate(idx):
            m = _metrics(y[ii], p[ii])
            R[b] = [m[k] for k in METRICS]
        reps[key] = R
        row = {"model_key": key, "modelo": MODEL_LABELS[key]}
        for j, k in enumerate(METRICS):
            lo, hi = np.percentile(R[:, j], [2.5, 97.5])
            row.update({k: point[k], f"{k}_ci_low": lo, f"{k}_ci_high": hi})
        rows.append(row)
        if verbose:
            print(f"  [test] {key:<18} AUC={point['roc_auc']:.4f} ({time.perf_counter() - t0:.0f}s)")
    return pd.DataFrame(rows), reps


def falsification_on_test(y: np.ndarray, probas: dict[str, np.ndarray], reps: dict[str, np.ndarray]) -> pd.DataFrame:
    """Diferenças pareadas (mesmas reamostras) de ROC-AUC e PR-AUC: Cenários A e B no Teste."""
    pairs = [
        ("gradient_boosting", "logistic_l2", "Cenário A"),
        ("gradient_boosting", "logistic_l1", "Cenário A"),
        ("random_forest", "logistic_l2", "Cenário A"),
        ("random_forest", "logistic_l1", "Cenário A"),
        ("gradient_boosting", "random_forest", "Cenário B"),
        ("gradient_boosting", "mlp", "Ensemble vs. melhor base"),
        ("random_forest", "mlp", "Ensemble vs. melhor base"),
        ("mlp", "logistic_l2", "Não-linearidade"),
    ]
    rows = []
    for a, b, scen in pairs:
        for j, metric in ((0, "roc_auc"), (1, "pr_auc")):
            d = reps[a][:, j] - reps[b][:, j]
            obs = _metrics(y, probas[a])[metric] - _metrics(y, probas[b])[metric]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append(
                {
                    "cenario": scen, "modelo_a": a, "modelo_b": b, "metrica": metric,
                    "delta": obs, "ci_low": lo, "ci_high": hi, "p_le_0": float(np.mean(d <= 0)),
                    "significativo_95": bool(lo > 0 or hi < 0),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Calibração pós-hoc (ajustada na Validação)
# ---------------------------------------------------------------------------
def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(kind: str, p: np.ndarray, y: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Retorna uma função p ↦ p calibrada. `kind` ∈ {'none', 'platt', 'isotonic'}."""
    if kind == "none":
        return lambda q: np.asarray(q, dtype=float)
    if kind == "platt":
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p), y)
        return lambda q: lr.predict_proba(_logit(np.asarray(q)))[:, 1]
    if kind == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return lambda q: iso.predict(np.asarray(q))
    raise ValueError(kind)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """ECE com 15 *bins* de largura igual: Σ_b (n_b/n)·|ȳ_b - p̄_b|."""
    bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(ece)


def select_calibrator_cv(p_val: np.ndarray, y_val: np.ndarray, n_splits: int = 5) -> pd.DataFrame:
    """
    Escolha do calibrador **dentro da Validação** por *cross-fitting* (5 *folds*): cada
    calibrador é ajustado em 4/5 da Validação e pontuado no 1/5 restante (Brier OOF).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    for kind in ("none", "platt", "isotonic"):
        oof = np.empty_like(p_val)
        for tr, te in skf.split(p_val.reshape(-1, 1), y_val):
            oof[te] = fit_calibrator(kind, p_val[tr], y_val[tr])(p_val[te])
        rows.append(
            {
                "calibrador": kind,
                "oof_brier": brier_score_loss(y_val, oof),
                "oof_log_loss": log_loss(y_val, np.clip(oof, 1e-6, 1 - 1e-6)),
                "oof_ece": expected_calibration_error(y_val, oof),
            }
        )
    return pd.DataFrame(rows)


def calibration_on_test(
    y_val: np.ndarray, p_val: np.ndarray, y_test: np.ndarray, p_test: np.ndarray, idx: np.ndarray
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Ajusta Platt/Isotônica na Validação e mede Brier, Log-Loss, ECE e AUC no Teste (IC bootstrap)."""
    rows, calibrated = [], {}
    for kind in ("none", "platt", "isotonic"):
        q = fit_calibrator(kind, p_val, y_val)(p_test)
        calibrated[kind] = q
        brier_reps = np.array([brier_score_loss(y_test[ii], q[ii]) for ii in idx])
        ece_reps = np.array([expected_calibration_error(y_test[ii], q[ii]) for ii in idx[:500]])
        rows.append(
            {
                "calibrador": kind,
                "test_brier": brier_score_loss(y_test, q),
                "test_brier_ci_low": np.percentile(brier_reps, 2.5),
                "test_brier_ci_high": np.percentile(brier_reps, 97.5),
                "test_log_loss": log_loss(y_test, np.clip(q, 1e-6, 1 - 1e-6)),
                "test_ece": expected_calibration_error(y_test, q),
                "test_ece_ci_low": np.percentile(ece_reps, 2.5),
                "test_ece_ci_high": np.percentile(ece_reps, 97.5),
                "test_roc_auc": roc_auc_score(y_test, q),
                "mean_pred": float(q.mean()),
                "prevalence": float(y_test.mean()),
            }
        )
    df = pd.DataFrame(rows)
    base = calibrated["none"]
    for kind in ("platt", "isotonic"):
        d = np.array([brier_score_loss(y_test[ii], calibrated[kind][ii]) - brier_score_loss(y_test[ii], base[ii]) for ii in idx])
        df.loc[df.calibrador == kind, "delta_brier_vs_raw"] = brier_score_loss(y_test, calibrated[kind]) - brier_score_loss(y_test, base)
        df.loc[df.calibrador == kind, "delta_brier_ci_low"] = np.percentile(d, 2.5)
        df.loc[df.calibrador == kind, "delta_brier_ci_high"] = np.percentile(d, 97.5)
    return df, calibrated


# ---------------------------------------------------------------------------
# 3. Decisão sob Risco de Bayes
# ---------------------------------------------------------------------------
TAU_GRID = np.round(np.arange(0.01, 0.991, 0.005), 3)


def empirical_tau(y: np.ndarray, p: np.ndarray, cost: CostModel, grid: np.ndarray = TAU_GRID) -> float:
    """τ* empírico: minimiza o custo esperado observado (na Validação) sobre uma grade de limiares."""
    costs = np.array([cost.expected_cost(y, p >= t) for t in grid])
    return float(grid[int(np.argmin(costs))])


def _confusion(y: np.ndarray, flag: np.ndarray) -> dict[str, int]:
    y, flag = np.asarray(y, bool), np.asarray(flag, bool)
    return {"TP": int(np.sum(flag & y)), "FP": int(np.sum(flag & ~y)), "FN": int(np.sum(~flag & y)), "TN": int(np.sum(~flag & ~y))}


def decision_policies(
    y_val: np.ndarray, p_val_raw: np.ndarray, p_val_cal: np.ndarray,
    y_test: np.ndarray, p_test_raw: np.ndarray, p_test_cal: np.ndarray,
    cost: CostModel, idx: np.ndarray,
) -> pd.DataFrame:
    """
    Compara no Teste as políticas: ninguém, todos, τ = 0,50 (probabilidade bruta), τ* teórico
    (probabilidade calibrada) e τ* empírico (escolhido na Validação sobre a probabilidade bruta).
    """
    tau_emp = empirical_tau(y_val, p_val_raw, cost)
    policies = {
        "Ninguém (sem modelo)": np.zeros_like(y_test, dtype=bool),
        "Todos (sem modelo)": np.ones_like(y_test, dtype=bool),
        "τ = 0,50 (ingênuo)": p_test_raw >= 0.5,
        f"τ* teórico = {cost.tau_star:.3f} (calibrado)": p_test_cal >= cost.tau_star,
        f"τ* empírico = {tau_emp:.3f} (Validação)": p_test_raw >= tau_emp,
    }
    best_trivial = min(cost.expected_cost(y_test, policies["Ninguém (sem modelo)"]), cost.expected_cost(y_test, policies["Todos (sem modelo)"]))
    trivial_flags = policies["Todos (sem modelo)"] if cost.expected_cost(y_test, policies["Todos (sem modelo)"]) <= cost.expected_cost(y_test, policies["Ninguém (sem modelo)"]) else policies["Ninguém (sem modelo)"]
    rows = []
    for name, flag in policies.items():
        cm = _confusion(y_test, flag)
        c = cost.expected_cost(y_test, flag)
        saving_reps = np.array([cost.expected_cost(y_test[ii], trivial_flags[ii]) - cost.expected_cost(y_test[ii], flag[ii]) for ii in idx])
        cost_reps = np.array([cost.expected_cost(y_test[ii], flag[ii]) for ii in idx])
        rows.append(
            {
                "politica": name,
                "custo_por_paciente": c,
                "custo_ci_low": np.percentile(cost_reps, 2.5),
                "custo_ci_high": np.percentile(cost_reps, 97.5),
                "custo_por_1000": 1000 * c,
                "risco_bayes_efetivo": cost.bayes_risk(y_test, flag),
                "economia_vs_melhor_trivial": best_trivial - c,
                "economia_ci_low": np.percentile(saving_reps, 2.5),
                "economia_ci_high": np.percentile(saving_reps, 97.5),
                "frac_sinalizados": float(flag.mean()),
                "sensibilidade": cm["TP"] / max(cm["TP"] + cm["FN"], 1),
                "especificidade": cm["TN"] / max(cm["TN"] + cm["FP"], 1),
                "ppv": cm["TP"] / max(cm["TP"] + cm["FP"], 1),
                **cm,
            }
        )
    df = pd.DataFrame(rows)
    df.attrs.update({"tau_emp": tau_emp, "tau_teo": cost.tau_star, "best_trivial_cost": best_trivial})
    return df


def cost_sensitivity(
    y_val, p_val_raw, p_val_cal, y_test, p_test_raw, p_test_cal,
    efficacies=(0.09, 0.18, 0.27), c_readms=(5_000, 10_000, 15_000), c_ints=(250, 375, 500),
) -> pd.DataFrame:
    """Grade de sensibilidade de custos (27 cenários) avaliada no Teste."""
    rows = []
    for e in efficacies:
        for R in c_readms:
            for ci in c_ints:
                cm = CostModel(c_int=ci, c_readm=R, efficacy=e)
                none_c = cm.expected_cost(y_test, np.zeros_like(y_test, bool))
                all_c = cm.expected_cost(y_test, np.ones_like(y_test, bool))
                teo = cm.expected_cost(y_test, p_test_cal >= cm.tau_star)
                tau_e = empirical_tau(y_val, p_val_raw, cm)
                emp = cm.expected_cost(y_test, p_test_raw >= tau_e)
                naive = cm.expected_cost(y_test, p_test_raw >= 0.5)
                best_triv = min(none_c, all_c)
                rows.append(
                    {
                        "eficacia": e, "c_readm": R, "c_int": ci, "tau_teorico": cm.tau_star, "tau_empirico": tau_e,
                        "custo_ninguem": none_c, "custo_todos": all_c, "custo_tau05": naive,
                        "custo_tau_teorico": teo, "custo_tau_empirico": emp,
                        "melhor_trivial": "todos" if all_c <= none_c else "ninguém",
                        "economia_tau_teorico": best_triv - teo,
                        "economia_tau_teorico_pct": 100 * (best_triv - teo) / best_triv,
                        "economia_vs_tau05": naive - teo,
                        "frac_sinalizados_tau_teorico": float(np.mean(p_test_cal >= cm.tau_star)),
                    }
                )
    return pd.DataFrame(rows)


def savings_curve(y_test, p_test_cal, efficacies=None, c_readms=(5_000, 10_000, 15_000), c_int: float = 375.0) -> pd.DataFrame:
    """Economia (R$/paciente) do τ* teórico sobre a melhor política trivial, em função da eficácia."""
    efficacies = np.round(np.arange(0.03, 0.401, 0.01), 3) if efficacies is None else efficacies
    rows = []
    for R in c_readms:
        for e in efficacies:
            cm = CostModel(c_int=c_int, c_readm=R, efficacy=float(e))
            best = min(cm.expected_cost(y_test, np.zeros_like(y_test, bool)), cm.expected_cost(y_test, np.ones_like(y_test, bool)))
            rows.append({"c_readm": R, "eficacia": float(e), "tau_teorico": cm.tau_star,
                         "economia": best - cm.expected_cost(y_test, p_test_cal >= cm.tau_star)})
    return pd.DataFrame(rows)


def risk_curve(y: np.ndarray, p: np.ndarray, cost: CostModel, grid: np.ndarray = TAU_GRID) -> pd.DataFrame:
    """Custo esperado por paciente em função de τ (para a figura)."""
    return pd.DataFrame(
        {"tau": grid, "custo_por_paciente": [cost.expected_cost(y, p >= t) for t in grid],
         "frac_sinalizados": [float(np.mean(p >= t)) for t in grid]}
    )


def models_under_policy(art: ModelingArtifacts, cost: CostModel, keys=("logistic_l2", "logistic_l1", "cart", "mlp", "random_forest", "gradient_boosting")) -> pd.DataFrame:
    """Cada modelo calibrado (Platt, na Validação) e decidido em τ* teórico: custo no Teste + latência."""
    y_val, y_test = art.y_val, art.y_test
    rows = []
    for k in keys:
        cal = fit_calibrator("platt", art.val_proba[k], y_val)
        q = cal(art.test_proba[k])
        flag = q >= cost.tau_star
        rows.append(
            {
                "model_key": k, "modelo": MODEL_LABELS[k],
                "test_roc_auc": roc_auc_score(y_test, art.test_proba[k]),
                "test_brier_platt": brier_score_loss(y_test, q),
                "test_ece_raw": expected_calibration_error(y_test, art.test_proba[k]),
                "test_ece_platt": expected_calibration_error(y_test, q),
                "custo_tau_teorico": cost.expected_cost(y_test, flag),
                "frac_sinalizados": float(flag.mean()),
                "fit_time_s": float(art.timings.loc[k, "fit_time_s"]),
                "latencia_us_por_paciente": float(art.timings.loc[k, "predict_val_us_per_sample"]),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Interpretabilidade pós-ajuste
# ---------------------------------------------------------------------------
def original_feature_map(art: ModelingArtifacts) -> list[str]:
    """
    Para cada uma das 158 colunas transformadas, devolve o nome da variável original
    (lido do `ColumnTransformer` ajustado: `categories_` e `drop_idx_` de cada OneHotEncoder).
    """
    prep = art.pipelines[art.champion_key].named_steps["preprocessor"]
    owners: list[str] = []
    for _, pipe, cols in prep.transformers_:
        if pipe == "drop" or len(cols) == 0:
            continue
        enc = pipe.named_steps.get("encoder") if hasattr(pipe, "named_steps") else None
        if enc is None:
            owners.extend(cols)
            continue
        drop_idx = getattr(enc, "drop_idx_", None)
        for i, col in enumerate(cols):
            n = len(enc.categories_[i])
            if drop_idx is not None and drop_idx[i] is not None:
                n -= 1
            owners.extend([col] * n)
    if len(owners) != len(art.feature_names):
        raise RuntimeError(f"Mapeamento inconsistente: {len(owners)} vs {len(art.feature_names)} colunas.")
    return owners


def importance_table(art: ModelingArtifacts, splits: DataSplits, n_repeats: int = 10, verbose: bool = True) -> pd.DataFrame:
    """
    Tabela por variável **original** (42): MDI da RF, ganho do LightGBM (análogo de MDI),
    MDA (queda de ROC-AUC por permutação no Teste, RF e GB) e max |β| da Logística L1/L2.
    MDI/ganho/|β| das colunas One-Hot são agregados por soma (MDI) ou máximo (|β|).
    """
    owners = np.array(original_feature_map(art))
    df = pd.DataFrame(index=pd.Index(list(splits.X_test.columns), name="feature"))

    rf = art.get_estimator("random_forest").feature_importances_
    df["mdi_rf"] = pd.Series(rf, index=owners).groupby(level=0).sum()
    gb = art.get_estimator("gradient_boosting").booster_
    gain = gb.feature_importance("gain").astype(float)
    split = gb.feature_importance("split").astype(float)
    df["gain_gb"] = pd.Series(gain / gain.sum(), index=owners).groupby(level=0).sum()
    df["split_gb"] = pd.Series(split / split.sum(), index=owners).groupby(level=0).sum()
    for k in ("logistic_l1", "logistic_l2"):
        coef = np.abs(art.get_estimator(k).coef_.ravel())
        df[f"abs_beta_{k[-2:]}"] = pd.Series(coef, index=owners).groupby(level=0).max()

    X_te, y_te = splits.X_test, splits.y_test
    for k, col in (("gradient_boosting", "mda_gb"), ("random_forest", "mda_rf")):
        t0 = time.perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = permutation_importance(art.pipelines[k], X_te, y_te, scoring="roc_auc", n_repeats=n_repeats, random_state=RANDOM_SEED, n_jobs=1)
        df[col] = r.importances_mean
        df[f"{col}_std"] = r.importances_std
        if verbose:
            print(f"  [MDA] {k}: {time.perf_counter() - t0:.0f}s")
    df = df.fillna(0.0)
    groups = {c: g for g, cols in _feature_groups().items() for c in cols}
    df.insert(0, "grupo", [groups.get(c, "?") for c in df.index])
    df["n_colunas_ohe"] = pd.Series(owners).value_counts().reindex(df.index).fillna(0).astype(int)
    df["n_valores_unicos_treino"] = [splits.X_train[c].nunique() for c in df.index]
    return df.sort_values("mda_gb", ascending=False)


def _feature_groups() -> dict[str, list[str]]:
    from src.data import get_feature_groups

    return get_feature_groups()


def rank_correlations(imp: pd.DataFrame) -> pd.DataFrame:
    """Correlação de Spearman entre os rankings de importância (42 variáveis originais)."""
    cols = ["mdi_rf", "gain_gb", "split_gb", "mda_rf", "mda_gb", "abs_beta_l1", "abs_beta_l2"]
    return pd.DataFrame([[spearmanr(imp[a], imp[b]).statistic for b in cols] for a in cols], index=cols, columns=cols)


def partial_dependence_1d(pipeline, X: pd.DataFrame, feature: str, grid) -> pd.DataFrame:
    """PD(v) = (1/n) Σ_i p̂(x_i com x_feature := v), sobre uma amostra do Teste."""
    out = []
    for v in grid:
        Xc = X.copy()
        Xc[feature] = v
        out.append({"valor": v, "pd": float(pipeline.predict_proba(Xc)[:, 1].mean())})
    return pd.DataFrame(out)


def partial_dependence_2d(pipeline, X: pd.DataFrame, f1: str, g1, f2: str, g2) -> pd.DataFrame:
    rows = []
    for a in g1:
        for b in g2:
            Xc = X.copy()
            Xc[f1] = a
            Xc[f2] = b
            rows.append({f1: a, f2: b, "pd": float(pipeline.predict_proba(Xc)[:, 1].mean())})
    return pd.DataFrame(rows)


def pdp_analysis(art: ModelingArtifacts, splits: DataSplits, top_numeric: list[str], n_sample: int = 4000) -> dict[str, pd.DataFrame]:
    """PDPs do Campeão para as 2 variáveis numéricas mais influentes e interação A1Cresult × change."""
    X = splits.X_test.sample(n=min(n_sample, len(splits.X_test)), random_state=RANDOM_SEED)
    pipe = art.champion_pipeline
    out = {}
    for f in top_numeric:
        vals = np.sort(splits.X_train[f].dropna().unique())
        hi = np.quantile(splits.X_train[f].dropna(), 0.999)
        grid = vals[vals <= hi]
        if len(grid) > 40:
            grid = np.unique(np.quantile(splits.X_train[f].dropna(), np.linspace(0, 0.999, 40)).round())
        pdf = partial_dependence_1d(pipe, X, f, grid)
        pdf["freq_treino"] = [float(np.mean(splits.X_train[f] == v)) for v in pdf.valor]
        out[f"pdp_{f}"] = pdf
    a1c = ["None", "Norm", ">7", ">8"]
    pd2 = partial_dependence_2d(pipe, X, "A1Cresult", a1c, "change", ["No", "Ch"])
    obs = splits.X_train.assign(y=splits.y_train.values).groupby(["A1Cresult", "change"])["y"].agg(["mean", "size"]).reset_index()
    merged = pd2.merge(obs, on=["A1Cresult", "change"], how="left").rename(columns={"mean": "taxa_observada_treino", "size": "n_treino"})
    # "None" (exame não realizado) vira NaN ao reler o CSV; guardamos um rótulo explícito
    merged.insert(1, "A1Cresult_rotulo", merged["A1Cresult"].map({"None": "Nao medido", "Norm": "Normal", ">7": ">7", ">8": ">8"}))
    out["pdp_a1c_change"] = merged
    return out


# ---------------------------------------------------------------------------
# 5. Figuras
# ---------------------------------------------------------------------------
def _style(ax, title, xlabel, ylabel):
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


def _brl(x: float) -> str:
    return f"R$ {x:,.0f}".replace(",", ".")


def make_figure3(art, res, cost: CostModel, path: Path) -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8.8))
    y = art.y_test
    tm = res["test_metrics"].set_index("model_key")
    short = {"logistic_l2": "Logística L2", "mlp": "MLP", "random_forest": "Random Forest", "gradient_boosting": "Gradient Boosting"}

    ax = axes[0, 0]
    for k in CURVE_MODELS:
        fpr, tpr, _ = roc_curve(y, art.test_proba[k])
        ax.plot(fpr, tpr, color=COLORS[k], lw=2, label=f"{short[k]} ({tm.loc[k, 'roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="#bdbdbd", lw=1, ls="--")
    _style(ax, "(a) Curvas ROC no Teste", "Taxa de falsos positivos", "Sensibilidade")
    ax.legend(fontsize=7.5, frameon=False, loc="lower right", title="ROC-AUC", title_fontsize=7.5)

    ax = axes[0, 1]
    for k in CURVE_MODELS:
        prec, rec, _ = precision_recall_curve(y, art.test_proba[k])
        ax.plot(rec, prec, color=COLORS[k], lw=2, label=f"{short[k]} ({tm.loc[k, 'pr_auc']:.3f})")
    ax.axhline(y.mean(), color="#bdbdbd", lw=1, ls="--")
    ax.text(0.99, y.mean() + 0.01, f"prevalência = {y.mean():.3f}", ha="right", va="bottom", fontsize=7.5, color=INK_2)
    ax.set_ylim(0.3, 1.0)
    _style(ax, "(b) Curvas Precision-Recall no Teste", "Sensibilidade (recall)", "Precisão")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right", title="PR-AUC", title_fontsize=7.5)

    ax = axes[0, 2]
    cal = res["calibration"].set_index("calibrador")
    styles = {"none": ("Bruto", COLORS["gradient_boosting"], "-", "o"), "platt": ("Platt", "#3d3d3d", "-", "s"), "isotonic": ("Isotônica", "#9a9a9a", "--", "^")}
    for kind, q in res["calibrated_test"].items():
        lab, col, ls, mk = styles[kind]
        edges = np.quantile(q, np.linspace(0, 1, 13))
        bins = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, 11)
        mp = [q[bins == b].mean() for b in range(12) if (bins == b).any()]
        my = [y[bins == b].mean() for b in range(12) if (bins == b).any()]
        ax.plot(mp, my, color=col, ls=ls, marker=mk, ms=4, lw=1.8, label=f"{lab}  ECE={cal.loc[kind, 'test_ece']:.3f}")
    ax.plot([0, 1], [0, 1], color="#bdbdbd", lw=1, ls="--")
    ax.set_xlim(0.05, 0.95)
    ax.set_ylim(0.05, 0.95)
    _style(ax, "(c) Confiabilidade do Campeão (Teste)", "Probabilidade prevista (12 bins de igual massa)", "Frequência observada")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")

    ax = axes[1, 0]
    rc = res["risk_curve"]
    ax.plot(rc.tau, rc.custo_por_paciente, color=COLORS["gradient_boosting"], lw=2, label="GB calibrado (Platt)")
    pol = res["policies"]
    c_none = pol.loc[pol.politica.str.startswith("Ninguém"), "custo_por_paciente"].item()
    c_all = pol.loc[pol.politica.str.startswith("Todos"), "custo_por_paciente"].item()
    ax.axhline(c_all, color=INK_2, lw=1.2, ls="--", label=f"Intervir em todos ({_brl(c_all)})")
    ax.axhline(c_none, color=INK_2, lw=1.2, ls=":", label=f"Intervir em ninguém ({_brl(c_none)})")
    ts = cost.tau_star
    ct = float(np.interp(ts, rc.tau, rc.custo_por_paciente))
    ax.plot([ts], [ct], marker="o", ms=8, color=INK, zorder=5)
    ax.annotate(f"τ* = {ts:.3f}\n{_brl(ct)}", (ts, ct), xytext=(ts + 0.08, ct - 0.25 * (c_none - c_all) * 0.3), fontsize=8, color=INK, arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8))
    ax.set_xlim(0, 0.8)
    ax.set_ylim(min(rc.custo_por_paciente.min(), c_all) - 40, c_none + 60)
    _style(ax, "(d) Custo esperado por paciente vs. τ (Teste)", "Limiar τ sobre a probabilidade calibrada", "R$ por paciente")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left", bbox_to_anchor=(0.0, 0.93))

    ax = axes[1, 1]
    sc = res["savings_curve"]
    ramp = {5_000: "#9fe3d2", 10_000: "#00a888", 15_000: "#00664f"}
    for R, d in sc.groupby("c_readm"):
        ax.plot(d.eficacia, d.economia, color=ramp[R], lw=2, label=f"custo da readmissão = {_brl(R)}")
    ax.axhline(0, color="#bdbdbd", lw=1)
    ax.axvspan(0.09, 0.27, color="#f0f0f0", zorder=0)
    ax.axvline(cost.efficacy, color=INK_2, lw=1, ls="--")
    ax.text(cost.efficacy + 0.005, -0.06 * ax.get_ylim()[1], "e = 0,18 (faixa sombreada: IC 0,09–0,27)", fontsize=7.5, color=INK_2, va="top")
    _style(ax, "(e) Sensibilidade: economia do modelo vs. eficácia", "Eficácia da intervenção e (redução relativa de risco)", "Economia vs. melhor política trivial (R$/pac.)")
    ax.set_ylim(-0.12 * sc.economia.max(), sc.economia.max() * 1.1)
    ax.legend(fontsize=7.5, frameon=False, loc="center right")

    ax = axes[1, 2]
    pol = res["policies"].copy()
    labels = [p.replace(" (sem modelo)", "").replace(" (calibrado)", "\n(calibrado)").replace(" (Validação)", "\n(Validação)").replace(" (ingênuo)", "\n(ingênuo)") for p in pol.politica]
    yy = np.arange(len(pol))[::-1]
    ax.barh(yy, pol.custo_por_paciente, height=0.6, color="#c9c9c9", edgecolor="white")
    ax.errorbar(pol.custo_por_paciente, yy, xerr=[pol.custo_por_paciente - pol.custo_ci_low, pol.custo_ci_high - pol.custo_por_paciente], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
    for yi, r in zip(yy, pol.itertuples()):
        ax.text(r.custo_ci_high + 15, yi, f"{_brl(r.custo_por_paciente)}  ({100 * r.frac_sinalizados:.0f}% sinal.)", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(yy, labels, fontsize=7.5)
    lo = pol.custo_ci_low.min() - 150
    ax.set_xlim(lo, pol.custo_ci_high.max() + 650)
    _style(ax, "(f) Custo por paciente por política (IC 95%)", "R$ por paciente (eixo truncado)", "")
    ax.grid(axis="y", visible=False)

    fig.tight_layout(h_pad=2.2, w_pad=1.6)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def make_figure4(art, res, path: Path) -> Path:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.2))
    imp = res["importances"].copy()

    def _paired(ax, a_col, a_lab, title):
        share_a = imp[a_col] / imp[a_col].sum()
        mda = imp["mda_gb" if "gb" in a_col else "mda_rf"].clip(lower=0)
        share_m = mda / mda.sum()
        top = (share_a + share_m).sort_values(ascending=False).head(10).index[::-1]
        yy = np.arange(len(top))
        ax.barh(yy + 0.19, share_a[top], height=0.36, color="#3d3d3d", edgecolor="white", label=a_lab)
        ax.barh(yy - 0.19, share_m[top], height=0.36, color=COLORS["gradient_boosting"], edgecolor="white", label="MDA (permutação, Teste)")
        ax.set_yticks(yy, top, fontsize=7.5)
        _style(ax, title, "Participação na importância total", "")
        ax.grid(axis="y", visible=False)
        ax.legend(fontsize=7.5, frameon=False, loc="lower right")

    _paired(axes[0, 0], "mdi_rf", "MDI (impureza, Treino)", "(a) Random Forest: MDI vs. MDA")
    _paired(axes[0, 1], "gain_gb", "Ganho (split gain, Treino)", "(b) Gradient Boosting: ganho vs. MDA")

    for ax, key, lab in ((axes[0, 2], res["pdp_features"][0], "a"), (axes[1, 0], res["pdp_features"][1], "b")):
        d = res["pdp"][f"pdp_{key}"]
        ax.plot(d.valor, d.pd, color=COLORS["gradient_boosting"], lw=2, marker="o", ms=4)
        _style(ax, f"(c{'' if lab == 'a' else ''}) PDP do Campeão: {key}" if lab == "a" else f"(d) PDP do Campeão: {key}", key, "P(readmissão) média (PD)")
        ax2 = ax.inset_axes([0, 0, 1, 0.16])
        ax2.bar(d.valor, d.freq_treino, width=(d.valor.max() - d.valor.min()) / max(len(d) * 1.6, 1), color="#c9c9c9")
        ax2.set_axis_off()
        lo, hi = d.pd.min(), d.pd.max()
        ax.set_ylim(lo - 0.25 * (hi - lo) - 0.01, hi + 0.08 * (hi - lo) + 0.005)

    ax = axes[1, 1]
    d = res["pdp"]["pdp_a1c_change"]
    cats = ["None", "Norm", ">7", ">8"]
    x = np.arange(len(cats))
    for ch, col, mk, lab in (("No", "#9a9a9a", "o", "change = No"), ("Ch", COLORS["gradient_boosting"], "s", "change = Ch")):
        dd = d[d.change == ch].set_index("A1Cresult").loc[cats]
        ax.plot(x, dd.pd, color=col, marker=mk, lw=2, ms=6, label=f"PD — {lab}")
        ax.plot(x, dd.taxa_observada_treino, color=col, marker=mk, lw=1, ls=":", ms=4, mfc="white", label=f"taxa observada — {lab}")
    ax.set_xticks(x, ["Não medido", "Normal", ">7", ">8"], fontsize=8)
    _style(ax, "(e) Interação HbA1c × mudança de medicação", "A1Cresult", "P(readmissão)")
    ax.legend(fontsize=7, frameon=False, loc="upper right", ncol=1)

    ax = axes[1, 2]
    coef = res["beta_top"]
    yy = np.arange(len(coef))[::-1]
    cols = ["#ec4647" if b > 0 else "#257de0" for b in coef.beta]
    ax.barh(yy, coef.beta, height=0.6, color=cols, edgecolor="white")
    ax.axvline(0, color="#bdbdbd", lw=1)
    labels = [f"{f}  (MDA #{int(r)})" for f, r in zip(coef.feature, coef.rank_mda_gb)]
    ax.set_yticks(yy, labels, fontsize=7.2)
    _style(ax, r"(f) Logística $L_1$: maiores $|\hat\beta_j|$", r"$\hat\beta_j$ (log-odds; vermelho = ↑ risco, azul = ↓)", "")
    ax.grid(axis="y", visible=False)
    ax.text(0.99, 0.01, "(MDA #k) = posto da variável original na MDA do Campeão", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.2, color=INK_2)

    fig.tight_layout(h_pad=2.2, w_pad=1.6)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Orquestração
# ---------------------------------------------------------------------------
def run_evaluation(*, n_boot: int = 2000, n_repeats: int = 10, cache: bool = True, verbose: bool = True) -> dict[str, Any]:
    art = load_modeling_artifacts()
    splits = load_and_split_data(random_state=art.random_state)
    assert np.array_equal(art.y_test, splits.y_test.to_numpy()), "Teste desalinhado com os artefatos da Seção 4."
    TAB_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    cost = CostModel()
    y_val, y_test = art.y_val, art.y_test
    idx = bootstrap_indices(len(y_test), n_boot)
    res: dict[str, Any] = {}

    def cached(name: str, fn: Callable[[], pd.DataFrame], **kw) -> pd.DataFrame:
        path = TAB_DIR / f"{name}.csv"
        if cache and path.exists():
            if verbose:
                print(f"[evaluation] {name}: cache")
            return pd.read_csv(path, **kw)
        t0 = time.perf_counter()
        df = fn()
        df.to_csv(path, float_format="%.6f", index="index_col" in kw)
        if verbose:
            print(f"[evaluation] {name}: {time.perf_counter() - t0:.0f}s")
        return df

    # 1. Teste + falseamento
    if cache and (TAB_DIR / "tab5_teste_ic95.csv").exists() and (TAB_DIR / "tab5_falseamento_teste.csv").exists():
        res["test_metrics"] = pd.read_csv(TAB_DIR / "tab5_teste_ic95.csv")
        res["falsification"] = pd.read_csv(TAB_DIR / "tab5_falseamento_teste.csv")
    else:
        tm, reps = test_metrics_with_ci(y_test, art.test_proba, idx, verbose=verbose)
        fz = falsification_on_test(y_test, art.test_proba, reps)
        tm.to_csv(TAB_DIR / "tab5_teste_ic95.csv", index=False, float_format="%.6f")
        fz.to_csv(TAB_DIR / "tab5_falseamento_teste.csv", index=False, float_format="%.6f")
        res["test_metrics"], res["falsification"] = tm, fz

    # 2. Calibração do Campeão
    ck = art.champion_key
    p_val, p_test = art.val_proba[ck], art.test_proba[ck]
    res["calibrator_cv"] = select_calibrator_cv(p_val, y_val)
    res["calibrator_cv"].to_csv(TAB_DIR / "tab5_selecao_calibrador_validacao.csv", index=False, float_format="%.6f")
    chosen = res["calibrator_cv"].sort_values("oof_brier").iloc[0]["calibrador"]
    cal_df, cal_test = calibration_on_test(y_val, p_val, y_test, p_test, idx)
    cal_df["escolhido_na_validacao"] = cal_df.calibrador == chosen
    cal_df.to_csv(TAB_DIR / "tab5_calibracao_teste.csv", index=False, float_format="%.6f")
    res["calibration"], res["calibrated_test"], res["chosen_calibrator"] = cal_df, cal_test, chosen
    calibrate = fit_calibrator(chosen, p_val, y_val)
    p_val_cal, p_test_cal = calibrate(p_val), calibrate(p_test)

    # 3. Risco de Bayes
    pol = decision_policies(y_val, p_val, p_val_cal, y_test, p_test, p_test_cal, cost, idx[:1000])
    pol.to_csv(TAB_DIR / "tab5_politicas_bayes_teste.csv", index=False, float_format="%.6f")
    res["policies"] = pol
    res["risk_curve"] = risk_curve(y_test, p_test_cal, cost)
    res["sensitivity"] = cost_sensitivity(y_val, p_val, p_val_cal, y_test, p_test, p_test_cal)
    res["sensitivity"].to_csv(TAB_DIR / "tab5_sensibilidade_custos.csv", index=False, float_format="%.6f")
    res["savings_curve"] = savings_curve(y_test, p_test_cal)
    res["models_policy"] = models_under_policy(art, cost)
    res["models_policy"].to_csv(TAB_DIR / "tab5_tradeoff_modelos.csv", index=False, float_format="%.6f")

    # 4. Interpretabilidade
    res["importances"] = cached("tab5_importancias_mdi_mda_beta", lambda: importance_table(art, splits, n_repeats=n_repeats, verbose=verbose).reset_index(), )
    res["importances"] = res["importances"].set_index("feature")
    res["rank_corr"] = rank_correlations(res["importances"])
    res["rank_corr"].to_csv(TAB_DIR / "tab5_correlacao_rankings.csv", float_format="%.4f")
    numeric = set(_feature_groups()["numeric_count"]) | set(_feature_groups()["ordinal"])
    top_num = [f for f in res["importances"].sort_values("mda_gb", ascending=False).index if f in numeric][:2]
    res["pdp_features"] = top_num
    res["pdp"] = pdp_analysis(art, splits, top_num)
    for name, d in res["pdp"].items():
        d.to_csv(TAB_DIR / f"tab5_{name}.csv", index=False, float_format="%.6f")
    coefs = art.get_logistic_coefficients("logistic_l1").head(12).copy()
    owners = dict(zip(art.feature_names, original_feature_map(art)))
    top10 = set(res["importances"].sort_values("mda_gb", ascending=False).head(10).index)
    coefs["variavel_original"] = coefs.feature.map(owners)
    coefs["no_top10_ensemble"] = coefs.variavel_original.isin(top10)
    mda_rank = res["importances"]["mda_gb"].rank(ascending=False, method="min")
    coefs["rank_mda_gb"] = coefs.variavel_original.map(mda_rank).astype(int)
    coefs.to_csv(TAB_DIR / "tab5_beta_top_l1.csv", index=False, float_format="%.6f")
    res["beta_top"] = coefs

    make_figure3(art, res, cost, FIG_DIR / "fig3_roc_pr_calibracao_bayes.png")
    make_figure4(art, res, FIG_DIR / "fig4_mdi_mda_pdp_beta.png")
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-cache", action="store_true", help="recalcula bootstrap e permutação")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    out = run_evaluation(n_boot=args.n_boot, cache=not args.no_cache)
    with pd.option_context("display.width", 220, "display.max_columns", 30, "display.float_format", "{:.4f}".format):
        print(out["test_metrics"][["modelo", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", "pr_auc", "brier_score"]])
        print(out["falsification"])
        print(out["calibration"])
        print(out["policies"].drop(columns=["custo_por_1000"]))
