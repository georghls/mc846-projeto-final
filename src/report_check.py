"""Verificação automática de correspondência entre o código e o relatório (Seção 6).

Cada verificação lê um número recém-gerado em `outputs/tables/`, formata-o exatamente
como aparece no relatório (vírgula decimal no padrão LaTeX `0{,}660`, milhar com ponto
`69.987`) e confere:
1. **valor**: o número gerado, arredondado como no texto, é igual ao valor publicado;
2. **texto**: a forma escrita aparece no arquivo da seção em `report/` (quando a seção
   tem o `.md` versionado no repositório).

Verificações marcadas como `hardware=True` (tempos de treino/inferência) dependem da
máquina e são apenas informativas: não contam como falha.

Uso: `uv run python -m src.report_check` (após `src/main.py` ou dos módulos individuais).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pandas as pd

TAB = Path("outputs/tables")
REPORT = Path("report")
SECTION_FILES = {
    1: None,  # Seções 1–3 vivem apenas no Overleaf (sem .md versionado no repositório)
    2: None,
    3: None,
    4: REPORT / "topico4_modelagem_ensembles.md",
    5: REPORT / "topico5_resultados_decisao_xai.md",
    6: REPORT / "topico6_conclusao.md",
}


def br(x: float, decimals: int) -> str:
    """Formata como no relatório: 0.6596 → '0{,}660'; 69987 → '69.987'."""
    s = f"{abs(x):,.{decimals}f}"
    return s.replace(",", "§").replace(".", "{,}").replace("§", ".")


@dataclass
class Check:
    secao: int
    descricao: str
    publicado: str
    calcular: Callable[[], float]
    casas: int
    hardware: bool = False


# ---------------------------------------------------------------------------
# Leitores das tabelas geradas
# ---------------------------------------------------------------------------
def _t(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(TAB / name, **kw)


def s1(ind: str) -> Callable[[], float]:
    return lambda: float(_t("tab1_sanidade_resumo.csv").set_index("indicador").loc[ind, "valor"])


def s3(part: str) -> Callable[[], float]:
    return lambda: float(_t("tab3_particoes.csv").set_index("particao").loc[part, "n_pacientes"])


def val(model: str, col: str) -> Callable[[], float]:
    return lambda: float(_t("tab4_validacao_modelos.csv", index_col=0).loc[model, col])


def bv(model: str, col: str) -> Callable[[], float]:
    return lambda: float(_t("analysis_bias_variance.csv").set_index("model_key").loc[model, col])


def rho(mf: str) -> Callable[[], float]:
    return lambda: float(_t("analysis_rf_rho.csv", dtype={"max_features": str}).set_index("max_features").loc[mf, "rho"])


def fz_val(a: str, b: str) -> Callable[[], float]:
    def f():
        d = _t("analysis_falsification.csv")
        return float(d[(d.modelo_a == a) & (d.modelo_b == b)].delta_auc.iloc[0])
    return f


def test(model: str, col: str) -> Callable[[], float]:
    return lambda: float(_t("tab5_teste_ic95.csv").set_index("model_key").loc[model, col])


def fz_test(a: str, b: str, metric: str = "roc_auc", col: str = "delta") -> Callable[[], float]:
    def f():
        d = _t("tab5_falseamento_teste.csv")
        return float(d[(d.modelo_a == a) & (d.modelo_b == b) & (d.metrica == metric)][col].iloc[0])
    return f


def cal(kind: str, col: str) -> Callable[[], float]:
    return lambda: float(_t("tab5_calibracao_teste.csv").set_index("calibrador").loc[kind, col])


def pol(prefix: str, col: str) -> Callable[[], float]:
    def f():
        d = _t("tab5_politicas_bayes_teste.csv")
        return float(d[d.politica.str.startswith(prefix)][col].iloc[0])
    return f


def tau_emp() -> float:
    d = _t("tab5_politicas_bayes_teste.csv")
    name = d[d.politica.str.startswith("τ* empírico")].politica.iloc[0]
    return float(name.split("=")[1].split("(")[0])


def imp_ratio(feature: str) -> float:
    d = _t("tab5_importancias_mdi_mda_beta.csv").set_index("feature")
    mdi = d.mdi_rf.clip(lower=0) / d.mdi_rf.clip(lower=0).sum()
    mda = d.mda_rf.clip(lower=0) / d.mda_rf.clip(lower=0).sum()
    return float(mdi[feature] / mda[feature])


def pdp_inp(v: int) -> Callable[[], float]:
    return lambda: float(_t("tab5_pdp_number_inpatient.csv").set_index("valor").loc[v, "pd"])


def trade(model: str, col: str) -> Callable[[], float]:
    return lambda: float(_t("tab5_tradeoff_modelos.csv").set_index("model_key").loc[model, col])


CHECKS: list[Check] = [
    # Seção 1 — sanidade
    Check(1, "Internações brutas", "101.766", s1("n_internacoes_brutas"), 0),
    Check(1, "Pacientes únicos (brutos)", "71.518", s1("n_pacientes_unicos_brutos"), 0),
    Check(1, "Internações repetidas removidas", "30.248", s1("n_internacoes_repetidas"), 0),
    Check(1, "Óbitos/hospice removidos", "2.423", s1("n_obito_hospice"), 0),
    Check(1, "N final (pacientes únicos)", "69.987", s1("N_final"), 0),
    Check(1, "d final (atributos)", "42", s1("d_final"), 0),
    Check(1, "Prevalência do alvo (%)", "40{,}74", s1("prevalencia_readmissao_pct"), 2),
    Check(1, "Ausência em weight (%)", "96{,}86", s1("pct_ausente_weight"), 2),
    Check(1, "'None' em A1Cresult (%)", "83{,}28", s1("pct_none_A1Cresult"), 2),
    Check(1, "Skewness number_emergency", "21{,}23", s1("skew_number_emergency"), 2),
    Check(1, "Skewness number_inpatient", "5{,}59", s1("skew_number_inpatient"), 2),
    # Seção 3 — partições
    Check(3, "Treino (pacientes)", "48.990", s3("Treino"), 0),
    Check(3, "Validação (pacientes)", "10.498", s3("Validação"), 0),
    Check(3, "Teste Independente (pacientes)", "10.499", s3("Teste Independente"), 0),
    # Seção 4 — Validação
    Check(4, "ROC-AUC val — Gradient Boosting", "0{,}676", val("gradient_boosting", "val_roc_auc"), 3),
    Check(4, "ROC-AUC val — Random Forest", "0{,}671", val("random_forest", "val_roc_auc"), 3),
    Check(4, "ROC-AUC val — MLP", "0{,}671", val("mlp", "val_roc_auc"), 3),
    Check(4, "ROC-AUC val — Logística L2", "0{,}651", val("logistic_l2", "val_roc_auc"), 3),
    Check(4, "ROC-AUC val — CART podada", "0{,}635", val("cart", "val_roc_auc"), 3),
    Check(4, "ROC-AUC val — CART irrestrita", "0{,}540", val("cart_unrestricted", "val_roc_auc"), 3),
    Check(4, "PR-AUC val — Gradient Boosting", "0{,}577", val("gradient_boosting", "val_pr_auc"), 3),
    Check(4, "Brier val — Gradient Boosting", "0{,}2197", val("gradient_boosting", "val_brier_score"), 4),
    Check(4, "Viés²+ruído — CART irrestrita", "0{,}2260", bv("cart_unrestricted", "bias2_plus_noise_unbiased"), 4),
    Check(4, "Viés²+ruído — CART podada", "0{,}2255", bv("cart", "bias2_plus_noise_unbiased"), 4),
    Check(4, "Variância — CART irrestrita", "0{,}2210", bv("cart_unrestricted", "variance_unbiased"), 4),
    Check(4, "Viés²+ruído — Logística L2", "0{,}2251", bv("logistic_l2", "bias2_plus_noise_unbiased"), 4),
    Check(4, "Viés²+ruído — Gradient Boosting", "0{,}2190", bv("gradient_boosting", "bias2_plus_noise_unbiased"), 4),
    Check(4, "Variância — Gradient Boosting", "0{,}0016", bv("gradient_boosting", "variance_unbiased"), 4),
    Check(4, "Variância — Random Forest", "0{,}0005", bv("random_forest", "variance_unbiased"), 4),
    Check(4, "ρ inter-árvores (max_features=sqrt)", "0{,}006", rho("sqrt"), 3),
    Check(4, "ρ inter-árvores (max_features=1.0)", "0{,}016", rho("1.0"), 3),
    Check(4, "ΔAUC val GB − L2", "0{,}0247", fz_val("gradient_boosting", "logistic_l2"), 4),
    Check(4, "ΔAUC val GB − RF", "0{,}0047", fz_val("gradient_boosting", "random_forest"), 4),
    Check(4, "Tempo de treino GB (s)", "0{,}9", trade("gradient_boosting", "fit_time_s"), 1, hardware=True),
    # Seção 5 — Teste
    Check(5, "ROC-AUC teste — Gradient Boosting", "0{,}660", test("gradient_boosting", "roc_auc"), 3),
    Check(5, "IC95% inferior — GB", "0{,}649", test("gradient_boosting", "roc_auc_ci_low"), 3),
    Check(5, "IC95% superior — GB", "0{,}670", test("gradient_boosting", "roc_auc_ci_high"), 3),
    Check(5, "ROC-AUC teste — Random Forest", "0{,}657", test("random_forest", "roc_auc"), 3),
    Check(5, "ROC-AUC teste — MLP", "0{,}654", test("mlp", "roc_auc"), 3),
    Check(5, "ROC-AUC teste — Logística L2", "0{,}641", test("logistic_l2", "roc_auc"), 3),
    Check(5, "PR-AUC teste — Random Forest", "0{,}566", test("random_forest", "pr_auc"), 3),
    Check(5, "Brier teste — Gradient Boosting", "0{,}2228", test("gradient_boosting", "brier_score"), 4),
    Check(5, "ΔAUC teste GB − L2 (Cenário A)", "0{,}0188", fz_test("gradient_boosting", "logistic_l2"), 4),
    Check(5, "ΔAUC teste RF − L2 (Cenário A)", "0{,}0164", fz_test("random_forest", "logistic_l2"), 4),
    Check(5, "ΔAUC teste GB − RF (Cenário B)", "0{,}0025", fz_test("gradient_boosting", "random_forest"), 4),
    Check(5, "ΔPR-AUC teste GB − RF (Cenário B)", "0{,}0031", fz_test("gradient_boosting", "random_forest", "pr_auc"), 4),
    Check(5, "ΔAUC teste GB − MLP", "0{,}0051", fz_test("gradient_boosting", "mlp"), 4),
    Check(5, "ECE teste — bruto", "0{,}010", cal("none", "test_ece"), 3),
    Check(5, "ECE teste — Platt", "0{,}013", cal("platt", "test_ece"), 3),
    Check(5, "ECE teste — Isotônica", "0{,}023", cal("isotonic", "test_ece"), 3),
    Check(5, "τ* empírico (Validação)", "0{,}215", tau_emp, 3),
    Check(5, "Custo/paciente — τ*", "3.709", pol("τ* teórico", "custo_por_paciente"), 0),
    Check(5, "Custo/paciente — todos", "3.715", pol("Todos", "custo_por_paciente"), 0),
    Check(5, "Custo/paciente — ninguém", "4.074", pol("Ninguém", "custo_por_paciente"), 0),
    Check(5, "Custo/paciente — τ = 0,50", "3.908", pol("τ = 0,50", "custo_por_paciente"), 0),
    Check(5, "Economia τ* vs. todos (R$/pac.)", "6{,}4", pol("τ* teórico", "economia_vs_melhor_trivial"), 1),
    Check(5, "FN em τ = 0,50", "2.785", pol("τ = 0,50", "FN"), 0),
    Check(5, "Razão MDI/MDA — num_lab_procedures", "3{,}03", lambda: imp_ratio("num_lab_procedures"), 2),
    Check(5, "Razão MDI/MDA — number_inpatient", "0{,}24", lambda: imp_ratio("number_inpatient"), 2),
    Check(5, "PDP number_inpatient = 0", "0{,}39", pdp_inp(0), 2),
    Check(5, "PDP number_inpatient = 5", "0{,}81", pdp_inp(5), 2),
    Check(5, "Latência GB (µs/paciente)", "6{,}2", trade("gradient_boosting", "latencia_us_por_paciente"), 1, hardware=True),
    Check(5, "Latência RF (µs/paciente)", "32{,}8", trade("random_forest", "latencia_us_por_paciente"), 1, hardware=True),
    # Seção 6 — conclusão (números citados apenas na síntese)
    Check(6, "ROC-AUC teste — Campeão", "0{,}660", test("gradient_boosting", "roc_auc"), 3),
    Check(6, "ΔAUC teste GB − CART podada", "0{,}030", lambda: test("gradient_boosting", "roc_auc")() - test("cart", "roc_auc")(), 3),
    Check(6, "IC95% inferior ΔAUC GB − L2", "0{,}0129", fz_test("gradient_boosting", "logistic_l2", col="ci_low"), 4),
    Check(6, "IC95% superior ΔAUC GB − RF", "0{,}0072", fz_test("gradient_boosting", "random_forest", col="ci_high"), 4),
    Check(6, "Redução do Brier vs. baseline (%)", "7{,}7",
          lambda: 100 * (1 - test("gradient_boosting", "brier_score")() / test("dummy_majority", "brier_score")()), 1),
    Check(6, "Ausência em payer_code (%)", "39{,}6", s1("pct_ausente_payer_code"), 1),
    Check(6, "HbA1c medida (%)", "16{,}7", lambda: 100 - s1("pct_none_A1Cresult")(), 1),
    Check(6, "Prevalência early_30d (%)", "8{,}98", s1("prevalencia_early_30d_pct"), 2),
    Check(6, "Pacientes early_30d", "6.285", s1("n_early_30d"), 0),
    Check(6, "Custo evitado τ* vs. τ = 0,50 (R$/pac.)", "199",
          lambda: pol("τ = 0,50", "custo_por_paciente")() - pol("τ* teórico", "custo_por_paciente")(), 0),
]


def run_checks(extra: list[Check] | None = None, verbose: bool = True) -> pd.DataFrame:
    """Executa as verificações e salva `outputs/tables/tab6_verificacao_relatorio.csv`."""
    texts = {s: (p.read_text(encoding="utf-8") if p is not None and p.exists() else None) for s, p in SECTION_FILES.items()}
    rows = []
    for c in CHECKS + (extra or []):
        try:
            v = c.calcular()
            gerado = br(v, c.casas)
            ok_val = gerado == c.publicado
        except Exception as exc:  # tabela ausente, chave inexistente etc.
            v, gerado, ok_val = float("nan"), f"ERRO: {exc}", False
        txt = texts.get(c.secao)
        no_texto = None if txt is None else (c.publicado in txt)
        if c.hardware:
            status = "INFO (hardware)" if not ok_val else "OK"
        else:
            status = "OK" if ok_val and no_texto is not False else "FALHA"
        rows.append(
            {
                "secao": c.secao, "descricao": c.descricao, "publicado": c.publicado, "gerado": gerado,
                "valor_bruto": v, "valor_confere": ok_val,
                "presente_no_texto": "n/d (Overleaf)" if no_texto is None else no_texto, "status": status,
            }
        )
    df = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    df.to_csv(TAB / "tab6_verificacao_relatorio.csv", index=False)
    if verbose:
        n_fail = int((df.status == "FALHA").sum())
        print(f"[report_check] {len(df)} verificações: {int((df.status == 'OK').sum())} OK, "
              f"{n_fail} FALHA, {int(df.status.str.startswith('INFO').sum())} informativas (hardware)")
        if n_fail:
            print(df[df.status == "FALHA"][["secao", "descricao", "publicado", "gerado", "presente_no_texto"]].to_string(index=False))
    return df


if __name__ == "__main__":
    import sys

    sys.exit(1 if (run_checks().status == "FALHA").any() else 0)
