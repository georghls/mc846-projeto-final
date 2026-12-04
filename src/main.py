"""Pipeline integrador reprodutível ponta a ponta (Seção 6).

Executa, em ordem, todo o fluxo do projeto com `RANDOM_SEED = 42`:

    1. src/data.py               → auditoria de sanidade (tab1) e Figura 1
    2. src/preprocessing.py      → partições estratificadas, auditoria sem leakage (tab3)
    3. src/models.py             → tuning na Validação, Campeão e artefatos (tab4, predições)
    4. src/ensembles_analysis.py → curvas, sensibilidade e viés-variância (Figuras 2 e 2b)
    5. src/evaluation.py         → Teste, calibração, Risco de Bayes e XAI (tab5, Figuras 3 e 4)
    6. src/report_check.py       → confere os números gerados contra o texto do relatório (tab6)

Saídas: `outputs/figures/`, `outputs/tables/`, `outputs/predictions/`,
`outputs/models/` (não versionado) e `outputs/run_manifest.json`.

Uso (a partir da raiz do repositório):
    uv sync
    uv run python src/main.py                # reprodução a frio completa (~22 min em 2 núcleos)
    uv run python src/main.py --reuse        # reaproveita modelos e tabelas já calculados
    uv run python src/main.py --only-verify  # apenas a etapa 6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
import warnings
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# Permite `python src/main.py` (execução como script) além de `python -m src.main`
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.data import RANDOM_SEED, compute_sanity_summary, load_sanitized_data, make_sanity_figure  # noqa: E402

OUT = Path("outputs")
FIG, TAB = OUT / "figures", OUT / "tables"
PACKAGES = ("numpy", "pandas", "scikit-learn", "lightgbm", "scipy", "matplotlib", "seaborn", "joblib")


def _banner(i: int, title: str) -> None:
    print("\n" + "=" * 78 + f"\n[{i}/6] {title}\n" + "=" * 78, flush=True)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def stage_data() -> None:
    _banner(1, "Sanidade dos dados (src/data.py)")
    X, y = load_sanitized_data()
    assert X.shape == (69_987, 42), f"Coorte inesperada: {X.shape}"
    tab = compute_sanity_summary()
    tab.to_csv(TAB / "tab1_sanidade_resumo.csv", index=False, float_format="%.6f")
    make_sanity_figure(X, y, FIG / "fig1_sanidade_dados.png")
    print(f"N = {len(X):,} pacientes × d = {X.shape[1]} atributos; prevalência = {100 * y.mean():.2f}%")


def stage_preprocessing():
    from src.preprocessing import get_tuning_protocol_summary, load_and_split_data, validate_preprocessing_sanity

    _banner(2, "Partições e pré-processamento sem leakage (src/preprocessing.py)")
    splits = load_and_split_data(random_state=RANDOM_SEED)
    splits.assert_disjoint_indices()
    report = validate_preprocessing_sanity(splits)
    if not report.passed:
        raise RuntimeError("Auditoria de pré-processamento REPROVADA.")
    splits.summary().to_csv(TAB / "tab3_particoes.csv", index=False, float_format="%.6f")
    get_tuning_protocol_summary().to_csv(TAB / "tab3_protocolo_tuning.csv", index=False)
    print(splits.summary().to_string(index=False))
    print(f"Features: {report.n_features_in} → {report.n_features_out}; auditoria APROVADA")
    return splits


def stage_models(splits, reuse: bool):
    from src.models import load_modeling_artifacts, run_modeling

    _banner(3, "Modelagem, tuning na Validação e Campeão (src/models.py)")
    path = OUT / "models" / "modeling_artifacts.joblib"
    if reuse and path.exists():
        print(f"Reaproveitando {path}")
        return load_modeling_artifacts()
    return run_modeling(splits, random_state=RANDOM_SEED, verbose=True)


def stage_ensembles(artifacts, splits, reuse: bool) -> None:
    from src.ensembles_analysis import run_analysis

    _banner(4, "Análise mecanística viés-variância (src/ensembles_analysis.py)")
    run_analysis(artifacts, splits, cache=reuse, verbose=True)


def stage_evaluation(reuse: bool) -> None:
    from src.evaluation import run_evaluation

    _banner(5, "Teste, calibração, Risco de Bayes e XAI (src/evaluation.py)")
    run_evaluation(cache=reuse, verbose=True)


def stage_verify() -> pd.DataFrame:
    from src.report_check import run_checks

    _banner(6, "Verificação números gerados × relatório (src/report_check.py)")
    return run_checks(verbose=True)


def write_manifest(durations: dict[str, float], args: argparse.Namespace, checks: pd.DataFrame | None) -> Path:
    versions = {}
    for pkg in PACKAGES:
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    files = sorted([*FIG.glob("*.png"), *TAB.glob("*.csv")])
    manifest = {
        "gerado_em_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "random_seed": RANDOM_SEED,
        "modo": "reuso" if args.reuse else "frio (recalcula tudo)",
        "python": platform.python_version(),
        "plataforma": platform.platform(),
        "cpus": os.cpu_count(),
        "pacotes": versions,
        "duracao_s_por_etapa": {k: round(v, 1) for k, v in durations.items()},
        "verificacao_relatorio": None if checks is None else {
            "total": int(len(checks)),
            "ok": int((checks.status == "OK").sum()),
            "falhas": int((checks.status == "FALHA").sum()),
            "informativas_hardware": int(checks.status.str.startswith("INFO").sum()),
        },
        "sha256_16": {str(p): _sha256(p) for p in files},
    }
    path = OUT / "run_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reuse", action="store_true", help="reaproveita modelos e tabelas já existentes em outputs/")
    parser.add_argument("--only-verify", action="store_true", help="executa apenas a verificação código × relatório")
    args = parser.parse_args(argv)

    warnings.filterwarnings("ignore", message="Found unknown categories")
    np.random.seed(RANDOM_SEED)
    for d in (FIG, TAB, OUT / "predictions", OUT / "models"):
        d.mkdir(parents=True, exist_ok=True)

    durations: dict[str, float] = {}

    def timed(name: str, fn, *a):
        t0 = time.perf_counter()
        out = fn(*a)
        durations[name] = time.perf_counter() - t0
        print(f"→ etapa '{name}' concluída em {durations[name] / 60:.1f} min", flush=True)
        return out

    checks = None
    if not args.only_verify:
        timed("1_data", stage_data)
        splits = timed("2_preprocessing", stage_preprocessing)
        artifacts = timed("3_models", stage_models, splits, args.reuse)
        timed("4_ensembles_analysis", stage_ensembles, artifacts, splits, args.reuse)
        timed("5_evaluation", stage_evaluation, args.reuse)
    checks = timed("6_verify", stage_verify)
    path = write_manifest(durations, args, checks)
    total = sum(durations.values()) / 60
    n_fail = int((checks.status == "FALHA").sum())
    print("\n" + "=" * 78)
    print(f"Pipeline concluído em {total:.1f} min | manifesto: {path} | falhas de verificação: {n_fail}")
    print("=" * 78)
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
