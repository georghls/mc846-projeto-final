# Conclusão e Diagnóstico Crítico {#sec:conclusao}

## Síntese e Veredito da Hipótese Prévia {#subsec:veredito}

O **Gradient Boosting (LightGBM)**, selecionado apenas na Validação, é o
Modelo Campeão também no Teste Independente: ROC-AUC $= 0{,}660$ (IC
$95\%$ $[0{,}649;\,0{,}670]$), PR-AUC $= 0{,}563$ e Brier $= 0{,}2228$,
contra $0{,}2414$ do baseline majoritário
(Tabela [\[tab:resultados_teste\]](#tab:resultados_teste){reference-type="ref"
reference="tab:resultados_teste"}). Em ROC-AUC, o ganho é de $+0{,}019$
sobre a Logística, $+0{,}030$ sobre a CART podada e $+0{,}005$ sobre o
MLP. Confrontado com os critérios formais da
Seção [\[subsec:hipotese_previa\]](#subsec:hipotese_previa){reference-type="ref"
reference="subsec:hipotese_previa"}:

-   **Cenário A (fronteira log-linear) --- não ocorreu.** Os dois
    *Ensembles* superaram a Logística $L_1$/$L_2$ com IC *bootstrap*
    estritamente positivo
    ($\Delta\text{AUC}_{\text{GB}-L_2} = +0{,}0188$, IC
    $[+0{,}0129;\,+0{,}0245]$;
    $\Delta\text{AUC}_{\text{RF}-L_2} = +0{,}0164$, IC
    $[+0{,}0105;\,+0{,}0221]$). A decomposição da
    Seção [\[subsec:decomposicao_empirica\]](#subsec:decomposicao_empirica){reference-type="ref"
    reference="subsec:decomposicao_empirica"} localiza a diferença no
    **viés** ($0{,}2251$ vs. $0{,}2190$), e o GB restrito a *stumps*
    (modelo aditivo) cai ao nível da Logística: o ganho vem de
    interações.

-   **Cenário B (domínio de ruído puro) --- não ocorreu.** O Gradient
    Boosting não foi superado pela Random Forest
    ($\Delta\text{AUC}_{\text{GB}-\text{RF}} = +0{,}0025$, IC
    $[-0{,}0020;\,+0{,}0072]$; $\Delta\text{PR-AUC} = -0{,}0031$, IC
    $[-0{,}0091;\,+0{,}0030]$). Não houve sinal de sobreajuste ao ruído
    $\sigma_\varepsilon^2$: a variância do GB, embora $3\times$ a da RF
    ($0{,}0016$ vs. $0{,}0005$), foi compensada pelo menor viés.

A hipótese **sobreviveu aos dois testes de falseamento**. A previsão
central se confirmou com uma ressalva: a vantagem dos *Ensembles* sobre
o MLP regularizado é pequena (significativa só para o GB em ROC-AUC). O
resultado de maior impacto prático, porém, veio da decisão, não do
modelo: no Teste, trocar $\tau = 0{,}50$ por $\tau^*$ evita
$\text{R\$ } 199$ por paciente, enquanto trocar o pior pelo melhor
modelo em $\tau^*$ economiza apenas $\text{R\$ } 6$.

## Diagnóstico Crítico e Limitações {#subsec:diagnostico}

**Teto informacional ($\sigma_\varepsilon^2$).** Quatro famílias
não-lineares distintas (MLP, RF, GB e, com poda, a CART) convergem para
$\text{ROC-AUC} \approx 0{,}63$--$0{,}66$, e o Campeão reduz o Brier do
baseline em apenas $7{,}7\%$. O limite, portanto, está nos **dados**,
não na capacidade dos modelos. Faltam ao prontuário administrativo os
principais confundidores da readmissão: **adesão medicamentosa
pós-alta**, **suporte familiar**, **determinantes socioeconômicos** (o
único *proxy*, `payer_code`, foi descartado por $39{,}6\%$ de ausência),
**dose exata de insulina** (a base registra apenas *Up/Down/Steady/No*)
e **gravidade fisiológica fina** (sem sinais vitais nem valores
laboratoriais; HbA1c medida em só $16{,}7\%$ dos casos e `weight`
ausente em $96{,}9\%$).

**Limitações de desenho.** (i) *Validade externa*: dados de hospitais
dos EUA entre $1999$ e $2008$, avaliados com custos em reais da
Seção [\[sec:contextualizacao_sanidade\]](#sec:contextualizacao_sanidade){reference-type="ref"
reference="sec:contextualizacao_sanidade"}. (ii) *Desalinhamento do
alvo*: o alvo inclui readmissões após $30$ dias, enquanto a eficácia
$e = 0{,}18$ vem de ensaios de $30$ dias [@leppin2014preventing]. (iii)
*Atalhos de registro*: códigos administrativos de dado ausente (*"Not
Mapped"*, *"NULL"*) estão entre os maiores $|\hat\beta_j|$ e mudariam de
significado com qualquer alteração na prática de codificação. (iv)
*Otimismo de seleção*: *tuning* e seleção usaram a mesma Validação, e o
Campeão perdeu $0{,}016$ de AUC no Teste; validação cruzada aninhada
mediria essa variância. (v) Não auditamos *equidade* entre subgrupos de
raça, sexo e idade. (vi) MDA e PDP descrevem **associações aprendidas**,
não efeitos causais.

## Implicações Operacionais e Trabalhos Futuros {#subsec:futuro}

**Uso hospitalar.** Um protocolo de alta guiado pelo modelo deve: (1)
pontuar o paciente na alta e acionar o acompanhamento se a probabilidade
calibrada for $\ge \tau^* = C_{\text{int}}/(e\,C_{\text{readm}})$,
recalculando $\tau^*$ sempre que custos ou eficácia mudarem e **nunca**
usando $\tau = 0{,}50$; (2) monitorar *data drift* nas variáveis de
maior MDA (`number_inpatient`, `admission_source_id`, idade) e na taxa
de códigos ausentes; e (3) acompanhar ROC-AUC e ECE com rótulos
defasados, **recalibrando** (Platt numa janela recente) e reestimando
$\tau^*$ periodicamente, com retreino quando a calibração degradar. No
cenário central, o modelo funciona como **triagem negativa**: sinaliza
$92\%$ dos pacientes e identifica os $\approx 8\%$ que podem dispensar o
acompanhamento.

**Extensões.** (i) Prever a readmissão **precoce** ($<30$ dias,
`target_mode="early_30d"` em `src/data.py`). A prevalência cai para
$8{,}98\%$ ($6.285$ pacientes), o que torna o PR-AUC central e desloca
$\tau^*$, mas alinha o alvo à evidência de eficácia. (ii) Validação
temporal (treinar em anos iniciais, testar nos finais) e validação
cruzada aninhada. (iii) Auditoria de equidade e de calibração por
subgrupo. (iv) Modelagem de *uplift* [@gutierrez2017causal]: estimar
**quem se beneficia** da intervenção, e não apenas quem tem maior risco,
abandonando a premissa de eficácia homogênea $e$.

**Reprodutibilidade.** Todo o estudo é regenerado por `uv sync` seguido
de `uv run python src/main.py`, que encadeia `data` $\rightarrow$
`preprocessing` $\rightarrow$ `models` $\rightarrow$
`ensembles_analysis` $\rightarrow$ `evaluation` com `RANDOM_SEED = 42` e
confere automaticamente $73$ números publicados neste relatório contra
as tabelas geradas (`src/report_check.py`). Num teste a frio (ambiente
recriado com `uv sync –frozen`, sem `outputs/`), o pipeline levou $22$
minutos em $2$ núcleos de CPU e reproduziu **exatamente** todas as
métricas: as tabelas e predições coincidem célula a célula com as usadas
neste relatório, exceto as colunas de tempo de execução, que dependem do
hardware.
