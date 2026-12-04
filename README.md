# Predição de Readmissão Hospitalar em Pacientes Diabéticos

**MC886 — Aprendizado de Máquina Supervisionado (IC/UNICAMP) — Projeto Final**
George Henrique de Lima Sá (RA 231529) · Lucas Vieira Rosa de Menezes (RA 240195)

Classificação binária da readmissão hospitalar (qualquer readmissão, `<30` ou `>30` dias) na base
[Diabetes 130-US hospitals, 1999–2008 (UCI)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008),
com ênfase em premissas teóricas, *Ensembles* (Random Forest e Gradient Boosting), decomposição
viés-variância, calibração probabilística, decisão sob Risco de Bayes e interpretabilidade.

| Resultado (Teste Independente, n = 10.499) | Valor |
|---|---|
| Modelo Campeão | Gradient Boosting (LightGBM) |
| ROC-AUC / PR-AUC | 0,660 [0,649; 0,670] / 0,563 |
| Ganho sobre a Logística L2 (ΔROC-AUC) | +0,019 [+0,013; +0,025] |
| Limiar de Bayes τ* (cenário central de custos) | 0,208 |
| Custo evitado por τ* vs. τ = 0,50 | R$ 199 por paciente |

---

## 1. Reprodução em dois comandos

Pré-requisito: [uv](https://docs.astral.sh/uv/) instalado. A versão do Python (3.12) é fixada por
`.python-version` e todas as dependências por `uv.lock`.

```bash
uv sync                          # cria .venv com as versões exatas do uv.lock
uv run python src/main.py        # executa o pipeline completo (a frio)
```

O pipeline roda as 6 etapas abaixo com `RANDOM_SEED = 42`, regenera **todas** as figuras e tabelas
e, ao final, confere automaticamente os números gerados contra o texto do relatório.

| Etapa | Módulo | Gera |
|---|---|---|
| 1. Sanidade dos dados | `src/data.py` | `tables/tab1_sanidade_resumo.csv`, `figures/fig1_sanidade_dados.png` |
| 2. Partições e pré-processamento sem *leakage* | `src/preprocessing.py` | `tables/tab3_particoes.csv`, `tables/tab3_protocolo_tuning.csv` |
| 3. Tuning na Validação e Campeão | `src/models.py` | `tables/tab4_validacao_modelos.csv`, `tables/tuning_*.csv`, `predictions/*.csv`, `models/*.joblib` |
| 4. Viés-variância e sensibilidade | `src/ensembles_analysis.py` | `tables/analysis_*.csv`, `figures/fig2_*.png`, `figures/fig2b_*.png` |
| 5. Teste, calibração, Bayes e XAI | `src/evaluation.py` | `tables/tab5_*.csv`, `figures/fig3_*.png`, `figures/fig4_*.png` |
| 6. Verificação código × relatório | `src/report_check.py` | `tables/tab6_verificacao_relatorio.csv` |

Todos os caminhos acima são relativos a `outputs/`. Cada execução grava também
`outputs/run_manifest.json` (versões dos pacotes, plataforma, duração de cada etapa, resultado da
verificação e *hash* SHA-256 de cada figura e tabela).

### Opções úteis

```bash
uv run python src/main.py --reuse        # reaproveita modelos/tabelas existentes (~1 min)
uv run python src/main.py --only-verify  # só a verificação código × relatório
uv run python -m src.models              # etapas individuais também rodam isoladamente
uv run python -m src.ensembles_analysis
uv run python -m src.evaluation
```

**Tempo da reprodução a frio:** cerca de 22 min numa máquina com 2 núcleos de CPU
(modelos ≈ 6 min; análise viés-variância ≈ 10 min; avaliação no Teste ≈ 6,5 min, com
*bootstrap* de 2.000 reamostras e importância por permutação).

---

## 2. Estrutura do repositório

```
.
├── .python-version          # Python 3.12
├── pyproject.toml / uv.lock # dependências exatas (scikit-learn 1.9.1, lightgbm 4.7.0, ...)
├── data/
│   ├── diabetic_data.csv    # base UCI (baixada automaticamente por src/data.py se ausente)
│   └── IDS_mapping.csv      # dicionário dos códigos administrativos
├── src/
│   ├── data.py              # Seção 1: carga, sanidade, Figura 1
│   ├── preprocessing.py     # Seção 3: split estratificado 70/15/15, ColumnTransformer, protocolo de tuning
│   ├── models.py            # Seção 4: baselines, 3 famílias base, 2 Ensembles, Campeão, contrato ModelingArtifacts
│   ├── ensembles_analysis.py# Seção 4: curvas, sensibilidade (M, max_depth, η), viés-variância, ρ da RF
│   ├── evaluation.py        # Seção 5: Teste com IC 95%, calibração, Risco de Bayes, MDI/MDA/PDP/β
│   ├── report_check.py      # Seção 6: verificação automática dos números do relatório
│   └── main.py              # Seção 6: pipeline integrador ponta a ponta
├── report/                  # textos das Seções 4–6 (.md e .tex para o Overleaf)
├── outputs/
│   ├── figures/             # fig1 … fig4 (versionadas)
│   ├── tables/              # todas as tabelas CSV (versionadas)
│   ├── predictions/         # probabilidades na Validação e no Teste (versionadas)
│   └── models/              # artefatos joblib (NÃO versionados; regenerados pela etapa 3)
├── topico1_sanidade_dados.ipynb        # notebook exploratório da Seção 1
└── projeto_apoio_gate_sanidade.ipynb
```

---

## 3. Garantias metodológicas

- **Sem vazamento:** o `ColumnTransformer` é ajustado apenas no Treino; hiperparâmetros, Campeão,
  calibrador e limiar τ* são escolhidos **somente na Validação**; o Teste Independente é usado uma
  única vez, para medir.
- **Pacientes independentes:** apenas a 1ª internação de cada `patient_nbr` (N = 69.987, d = 42).
- **Determinismo:** semente única `RANDOM_SEED = 42` (`src/data.py`) propagada a partições,
  estimadores, *bootstrap* e permutações.
- **Verificação automática:** `src/report_check.py` confere 73 números publicados (N, partições,
  AUCs, decomposição viés-variância, ρ, ΔAUC dos critérios de falseamento, ECE, custos de Bayes,
  razões MDI/MDA, PDP) e falha se algum divergir do texto.

### Observações de reprodutibilidade

- Tempos de treino/inferência citados no relatório dependem do hardware (2 núcleos na execução
  de referência) e são marcados como informativos na verificação.
- Numa execução a frio (`uv sync --frozen` sem `outputs/`), todas as tabelas e predições
  foram reproduzidas célula a célula, exceto as colunas de tempo de execução. Em outra
  máquina, o LightGBM e a Random Forest multithread podem variar na última casa decimal; os
  números do relatório têm 3–4 casas, e a verificação indicará qualquer divergência.
- Se `data/diabetic_data.csv` não existir, `src/data.py` baixa o zip oficial da UCI
  (requer acesso à internet).

---

## 4. Relatório

O relatório técnico é compilado no Overleaf (`main.tex`, com uma seção por arquivo
`topicoN_*.tex`). Os arquivos `report/topico4_*`, `report/topico5_*` e `report/topico6_*`
contêm as Seções 4–6 em Markdown (verificadas automaticamente) e em LaTeX.
