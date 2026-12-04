# Resultados, Decisão sob Risco de Bayes e Interpretabilidade Pós-Ajuste {#sec:resultados_decisao_xai}

Esta seção usa, pela primeira vez, o **Teste Independente**
($n = 10.499$; prevalência $40{,}74\%$). Todas as escolhas (modelo
campeão, calibrador e limiar $\tau^*$) foram feitas antes, na Validação;
o Teste apenas **mede** o que já estava decidido. Os intervalos de
confiança (IC $95\%$) vêm de $2.000$ reamostras *bootstrap* pareadas de
pacientes, as mesmas para todos os modelos. O código está em
`src/evaluation.py`, que consome o contrato `ModelingArtifacts` da
Seção [\[sec:modelagem_ensembles\]](#sec:modelagem_ensembles){reference-type="ref"
reference="sec:modelagem_ensembles"}.

## Avaliação no Teste Independente e Veredito da Hipótese {#subsec:avaliacao_teste}

::: {#tab:resultados_teste}
  **Modelo**                               **ROC-AUC**                                 **PR-AUC**                   **F1**          **Brier**           **Log-Loss**
  ------------------------- ------------------------------------------ ------------------------------------------ ----------- --------------------- --------------------
  Baseline majoritário                      $0{,}500$                       $0{,}407$ $[0{,}398;\,0{,}417]$        $0{,}000$       $0{,}2414$            $0{,}676$
  Baseline estratificado         $0{,}499$ $[0{,}489;\,0{,}508]$            $0{,}407$ $[0{,}396;\,0{,}417]$        $0{,}401$       $0{,}4825$            $16{,}67$
  Logística Ridge ($L_2$)        $0{,}641$ $[0{,}631;\,0{,}651]$            $0{,}543$ $[0{,}527;\,0{,}559]$        $0{,}377$       $0{,}2271$            $0{,}647$
  Logística Lasso ($L_1$)        $0{,}641$ $[0{,}631;\,0{,}651]$            $0{,}544$ $[0{,}527;\,0{,}560]$        $0{,}370$       $0{,}2271$            $0{,}647$
  CART irrestrita                $0{,}534$ $[0{,}524;\,0{,}543]$            $0{,}425$ $[0{,}414;\,0{,}437]$        $0{,}448$       $0{,}4505$            $15{,}56$
  CART podada                    $0{,}630$ $[0{,}619;\,0{,}640]$            $0{,}527$ $[0{,}511;\,0{,}542]$        $0{,}416$       $0{,}2297$            $0{,}652$
  MLP (ReLU)                     $0{,}654$ $[0{,}645;\,0{,}665]$            $0{,}556$ $[0{,}540;\,0{,}572]$        $0{,}394$       $0{,}2266$            $0{,}646$
  Random Forest                  $0{,}657$ $[0{,}647;\,0{,}667]$        $\mathbf{0{,}566}$ $[0{,}549;\,0{,}581]$   $0{,}379$       $0{,}2240$            $0{,}639$
  **Gradient Boosting**      $\mathbf{0{,}660}$ $[0{,}649;\,0{,}670]$       $0{,}563$ $[0{,}547;\,0{,}578]$        $0{,}439$   $\mathbf{0{,}2228}$   $\mathbf{0{,}636}$

  : Desempenho no Teste Independente ($n = 10.499$), com IC $95\%$
  *bootstrap* entre colchetes. F1 no limiar de referência
  $\tau = 0{,}50$.
:::

A Tabela [1](#tab:resultados_teste){reference-type="ref"
reference="tab:resultados_teste"} confirma no Teste a ordem observada na
Validação
(Tabela [\[tab:resultados_validacao\]](#tab:resultados_validacao){reference-type="ref"
reference="tab:resultados_validacao"}), com o recuo esperado de quem foi
selecionado na mesma partição usada para o *tuning*: o Gradient Boosting
cai de $0{,}676$ para $0{,}660$ ($-0{,}016$), a Random Forest de
$0{,}671$ para $0{,}657$, o MLP de $0{,}671$ para $0{,}654$ e a
Logística $L_2$ de $0{,}651$ para $0{,}641$. O Campeão lidera ROC-AUC,
Brier e Log-Loss; a RF tem o maior PR-AUC, mas a diferença para o GB não
é significativa (Tabela [2](#tab:falseamento_teste){reference-type="ref"
reference="tab:falseamento_teste"}). O F1 em $\tau = 0{,}50$ não ordena
bem os modelos (a CART irrestrita, a pior em ROC-AUC, tem F1
$= 0{,}448$), o que reforça que esse limiar arbitrário não deve guiar a
decisão (Seção [1.3](#subsec:decisao_bayes){reference-type="ref"
reference="subsec:decisao_bayes"}).

::: {#tab:falseamento_teste}
  **Comparação pareada no Teste**      $\boldsymbol{\Delta}$**ROC-AUC**         $\boldsymbol{\Delta}$**PR-AUC**
  --------------------------------- --------------------------------------- ---------------------------------------
  Cenário A: GB $-$ $L_2$            $+0{,}0188$ $[+0{,}0129;\,+0{,}0245]$   $+0{,}0195$ $[+0{,}0122;\,+0{,}0259]$
  Cenário A: RF $-$ $L_2$            $+0{,}0164$ $[+0{,}0105;\,+0{,}0221]$   $+0{,}0226$ $[+0{,}0151;\,+0{,}0296]$
  Cenário B: GB $-$ RF               $+0{,}0025$ $[-0{,}0020;\,+0{,}0072]$   $-0{,}0031$ $[-0{,}0091;\,+0{,}0030]$
  GB $-$ MLP                         $+0{,}0051$ $[+0{,}0005;\,+0{,}0103]$   $+0{,}0063$ $[+0{,}0000;\,+0{,}0130]$
  RF $-$ MLP                         $+0{,}0026$ $[-0{,}0022;\,+0{,}0077]$   $+0{,}0094$ $[+0{,}0025;\,+0{,}0165]$
  MLP $-$ $L_2$                      $+0{,}0137$ $[+0{,}0084;\,+0{,}0191]$   $+0{,}0132$ $[+0{,}0067;\,+0{,}0196]$

  : Critérios de falseamento da
  Seção [\[subsec:hipotese_previa\]](#subsec:hipotese_previa){reference-type="ref"
  reference="subsec:hipotese_previa"} no Teste Independente (diferenças
  pareadas, IC $95\%$ *bootstrap*). GB: Gradient Boosting; RF: Random
  Forest; $L_2$: Logística Ridge. Com $L_1$ no lugar de $L_2$, os
  $\Delta$ROC-AUC são $+0{,}0187$ (GB) e $+0{,}0162$ (RF), também
  significativos.
:::

**Veredito da hipótese
(Tabela [2](#tab:falseamento_teste){reference-type="ref"
reference="tab:falseamento_teste"}):** a hipótese registrada na
Seção [\[subsec:hipotese_previa\]](#subsec:hipotese_previa){reference-type="ref"
reference="subsec:hipotese_previa"} **não foi refutada**. **Cenário A**
não ocorre: ambos os *Ensembles* superam a Logística ($L_1$ e $L_2$) em
ROC-AUC e PR-AUC com IC estritamente positivo, logo a fronteira de Bayes
não é essencialmente log-linear. **Cenário B** também não ocorre: a RF
não supera o Gradient Boosting em nenhuma das duas métricas (ambos os IC
contêm zero). A **previsão central** se confirma com ressalvas. Os dois
*Ensembles* superam os três modelos base em PR-AUC (o GB sobre o MLP no
limite da significância, com IC começando em $+0{,}0000$); em ROC-AUC, o
GB supera o MLP por margem pequena, mas significativa ($+0{,}0051$),
enquanto a RF não se distingue do MLP. O GB tem o maior ROC-AUC, mas
divide o topo do PR-AUC com a RF. Na Validação
(Seção [\[subsec:decomposicao_empirica\]](#subsec:decomposicao_empirica){reference-type="ref"
reference="subsec:decomposicao_empirica"}) o MLP empatava com os dois
*Ensembles*; no Teste, a vantagem do GB sobre ele passou a ser
significativa.

## Discriminação e Calibração Probabilística {#subsec:calibracao}

![Teste Independente. (a) Curvas ROC e (b) Precision-Recall; (c)
diagrama de confiabilidade do Campeão (12 *bins* de igual massa) antes e
depois da pós-calibração ajustada na Validação; (d) custo hospitalar
esperado por paciente em função de $\tau$; (e) economia do modelo sobre
a melhor política trivial em função da eficácia da intervenção; (f)
custo por paciente de cada política, com IC
$95\%$.](./fig3_roc_pr_calibracao_bayes.png){#fig:roc_pr_calibracao_bayes
width="\\textwidth"}

As curvas ROC e PR
(Fig. [1](#fig:roc_pr_calibracao_bayes){reference-type="ref"
reference="fig:roc_pr_calibracao_bayes"}a--b) mostram os três modelos
não-lineares praticamente sobrepostos e a Logística ligeiramente abaixo
em toda a faixa de operação, sem cruzamentos relevantes. Para a
calibração, o calibrador foi escolhido **dentro da Validação** por
validação cruzada de $5$ *folds* (Brier fora da dobra): sem calibração
$0{,}21965$, Platt $0{,}21962$ [@platt1999probabilistic] e Isotônica
$0{,}21987$ [@zadrozny2002transforming]. Platt venceu por margem
desprezível, ou seja, na prática empatou com não calibrar. O Teste
confirma esse quadro
(Fig. [1](#fig:roc_pr_calibracao_bayes){reference-type="ref"
reference="fig:roc_pr_calibracao_bayes"}c). O LightGBM bruto **já sai
bem calibrado** (ECE $= 0{,}010$; probabilidade média $0{,}409$
vs. prevalência $0{,}407$). Platt não melhora nada
($\Delta\text{Brier} = +0{,}0001$, IC $[-0{,}0000;\,+0{,}0002]$; ECE
$0{,}013$), e a Isotônica **piora significativamente**
($\Delta\text{Brier} = +0{,}0006$, IC $[+0{,}0002;\,+0{,}0011]$; ECE
$0{,}023$), porque sobreajusta sua função em escada aos $10.498$
pacientes da Validação. A explicação é estrutural: o Boosting minimiza
diretamente a Log-Loss binária, uma regra de pontuação estritamente
própria, com árvores rasas e *shrinkage*. Os demais modelos se
beneficiam mais da pós-calibração: o MLP vai de ECE $0{,}045$ para
$0{,}012$ com Platt, e a RF, cuja média de votos comprime as
probabilidades em direção ao centro, de $0{,}023$ para $0{,}015$
(Tabela [5](#tab:tradeoff){reference-type="ref"
reference="tab:tradeoff"}). Mantivemos Platt no Campeão por ter sido a
escolha da Validação; com ele, as probabilidades são praticamente as
mesmas do modelo bruto.

## Decisão sob Risco de Bayes {#subsec:decisao_bayes}

**Matriz de custos operacionais.** A
Seção [\[sec:contextualizacao_sanidade\]](#sec:contextualizacao_sanidade){reference-type="ref"
reference="sec:contextualizacao_sanidade"} fixou o custo de uma
readmissão, $C_{\text{readm}}$, entre R\$ 5.000 e R\$ 15.000, e o do
acompanhamento preventivo, $C_{\text{int}}$, entre R\$ 250 e R\$ 500.
Usar $C_{\text{FN}} = C_{\text{readm}}$ diretamente na
Eq. [\[eq:risco_bayes\]](#eq:risco_bayes){reference-type="eqref"
reference="eq:risco_bayes"} pressupõe que a intervenção evita **toda**
readmissão. Com essa premissa, $\tau^* \le 0{,}091$, abaixo da menor
probabilidade que o Campeão atribui a qualquer paciente da Validação
($0{,}059$), e a regra ótima seria sinalizar praticamente $100\%$ dos
pacientes, tornando o modelo irrelevante. O custo de um verdadeiro
positivo deve incluir as readmissões que a intervenção **não** evita.
Seja $e$ a eficácia da intervenção (redução relativa do risco de
readmissão). Os custos por célula são $C_{\text{TN}} = 0$,
$C_{\text{FP}} = C_{\text{int}}$, $C_{\text{FN}} = C_{\text{readm}}$ e
$C_{\text{TP}} = C_{\text{int}} + (1-e)\,C_{\text{readm}}$. Como a
decisão depende apenas das diferenças de custo [@elkan2001foundations],
o custo esperado por paciente é exatamente a
Eq. [\[eq:risco_bayes\]](#eq:risco_bayes){reference-type="eqref"
reference="eq:risco_bayes"} somada a uma constante, com custos
**efetivos**: $$\begin{aligned}
    \mathbb{E}[\text{custo}] &= \pi\big[(1-e)C_{\text{readm}} + C_{\text{int}}\big] + \mathcal{R}(\hat{y}_\tau),
    \qquad
    \mathcal{R}(\hat{y}_\tau) = \pi\,C^{\text{ef}}_{\text{FN}}\,\text{FNR}(\tau) + (1-\pi)\,C_{\text{FP}}\,\text{FPR}(\tau),\\
    C^{\text{ef}}_{\text{FN}} &= e\,C_{\text{readm}} - C_{\text{int}},
    \qquad
    C_{\text{FP}} = C_{\text{int}},
    \qquad
    \tau^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C^{\text{ef}}_{\text{FN}}} = \frac{C_{\text{int}}}{e\,C_{\text{readm}}}.
\end{aligned}
\label{eq:custo_efetivo}$$ Fixamos o cenário central nos pontos médios
das faixas da Seção 1 ($C_{\text{int}} = \text{R\$ } 375$,
$C_{\text{readm}} = \text{R\$ } 10.000$) e $e = 0{,}18$, da meta-análise
de $42$ ensaios randomizados de intervenções pós-alta (risco relativo
combinado $0{,}82$, IC $95\%$
$0{,}73$--$0{,}91$) [@leppin2014preventing]. Assim,
$C^{\text{ef}}_{\text{FN}} = \text{R\$ } 1.425$ e
$\tau^*_{\text{teórico}} = 0{,}208$, aplicado à probabilidade calibrada.
Em paralelo, o $\tau^*$ **empírico**, que minimiza o custo observado na
Validação sobre a probabilidade bruta, foi $0{,}215$. A concordância
entre os dois é mais uma evidência de boa calibração.

::: {#tab:politicas_bayes}
  **Política**                              **R\$/pac.**            **Economia (R\$/pac.)**          **Sinal.**   **Sens.**   **Espec.**   **FN**    **FP**
  -------------------------------------- ------------------ --------------------------------------- ------------ ----------- ------------ --------- ---------
  Ninguém                                     $4.074$                       $-358$                     $0\%$      $0{,}000$   $1{,}000$    $4.277$     $0$
  Todos                                       $3.715$                         ---                     $100\%$     $1{,}000$   $0{,}000$      $0$     $6.222$
  $\tau = 0{,}50$ (ingênuo)                   $3.908$               $-193$ $[-208;\,-179]$             $24\%$     $0{,}349$   $0{,}834$    $2.785$   $1.035$
  $\tau^*_{\text{teórico}} = 0{,}208$     $\mathbf{3.709}$   $\mathbf{+6{,}4}$ $[+3{,}0;\,+9{,}9]$     $92\%$     $0{,}969$   $0{,}110$     $132$    $5.540$
  $\tau^*_{\text{empírico}} = 0{,}215$        $3.709$            $+6{,}4$ $[+3{,}2;\,+9{,}8]$          $93\%$     $0{,}971$   $0{,}105$     $125$    $5.567$

  : Custo hospitalar esperado no Teste sob o cenário central
  ($C_{\text{int}} = \text{R\$ } 375$,
  $C_{\text{readm}} = \text{R\$ } 10.000$, $e = 0{,}18$). Economia em
  relação a "intervir em todos", a melhor política sem modelo. IC $95\%$
  *bootstrap*.
:::

**Resultado no Teste
(Tabela [3](#tab:politicas_bayes){reference-type="ref"
reference="tab:politicas_bayes"} e
Fig. [1](#fig:roc_pr_calibracao_bayes){reference-type="ref"
reference="fig:roc_pr_calibracao_bayes"}d,f):** o limiar ingênuo
$\tau = 0{,}50$ é **a pior política com modelo**. Ele deixa passar
$65\%$ das readmissões ($2.785$ FN) e custa $\text{R\$ } 193$ a mais por
paciente do que intervir em todos, o que equivale a $\text{R\$ } 199$
mil por $1.000$ pacientes em relação a $\tau^*$. No cenário central, a
intervenção é barata frente ao custo evitável médio
($C_{\text{int}} = 375 < \pi\, e\, C_{\text{readm}} \approx 733$), então
intervir em todos já é quase ótimo. O papel do modelo em $\tau^*$ é
identificar os $\approx 8\%$ de menor risco que podem dispensar o
acompanhamento. Isso gera uma economia pequena, mas estatisticamente
positiva: $\text{R\$ } 6{,}4$ por paciente, IC $[3{,}0;\,9{,}9]$.

**Sensibilidade de custos
(Fig. [1](#fig:roc_pr_calibracao_bayes){reference-type="ref"
reference="fig:roc_pr_calibracao_bayes"}e e
`tab5_sensibilidade_custos.csv`):** nos $27$ cenários da grade
$e \in \{0{,}09;\,0{,}18;\,0{,}27\}$ $\times$
$C_{\text{readm}} \in \{5;\,10;\,15\}$ mil $\times$
$C_{\text{int}} \in \{250;\,375;\,500\}$, o valor do modelo depende
apenas de onde $\tau^*$ cai. Com $\tau^* \lesssim 0{,}15$ (intervenção
barata ou muito eficaz), intervir em todos é ótimo e o modelo agrega no
máximo $\text{R\$ } 2{,}2$ por paciente. Com
$\tau^* \approx 0{,}35$--$0{,}45$, o modelo separa de fato os pacientes
e a economia chega a $\text{R\$ } 46$--$51$ por paciente
($0{,}8$--$2{,}6\%$ do custo total). Com $\tau^* > 0{,}8$, intervir
deixa de compensar. Em **todos** os $27$ cenários, $\tau^*$ superou
$\tau = 0{,}50$ (de $\text{R\$ } 1$ a $\text{R\$ } 885$ por paciente), e
os custos com $\tau^*$ teórico e empírico diferiram em no máximo
$\text{R\$ } 2$ por paciente.

## Interpretabilidade Pós-Ajuste {#subsec:interpretabilidade}

![(a) Random Forest: MDI (impureza, Treino) vs. MDA (queda de ROC-AUC
por permutação no Teste, $10$ repetições); (b) Gradient Boosting: ganho
vs. MDA; (c--d) dependência parcial do Campeão para as duas variáveis
numéricas de maior MDA, com a distribuição no Treino em cinza; (e)
dependência parcial conjunta HbA1c $\times$ `change` (linhas cheias)
frente às taxas brutas observadas no Treino (pontilhadas); (f) maiores
$|\hat\beta_j|$ da Logística $L_1$, com o posto da variável original na
MDA do Campeão.](./fig4_mdi_mda_pdp_beta.png){#fig:mdi_mda_pdp_beta
width="\\textwidth"}

::: {#tab:mdi_mda}
                                                                                         **Posto (entre 42)**                 
  ----------------------- ------------- ------------- ------------- ------------------- ---------------------- -------------- ---------------------
  6-8 **Variável**         **Valores**   **MDI~RF~**   **MDA~RF~**       **Razão**           **MDI~RF~**        **MDA~GB~**    $|\hat\beta|_{L_1}$
  `number_inpatient`          $13$        $5{,}5\%$    $23{,}2\%$        $0{,}24$                $8$            $\mathbf{1}$           $5$
  `admission_source_id`       $16$        $3{,}8\%$     $9{,}8\%$        $0{,}39$                $13$               $2$                $1$
  `age_years`                 $10$        $5{,}0\%$     $6{,}0\%$        $0{,}84$                $9$                $3$               $22$
  `number_emergency`          $16$        $1{,}9\%$     $5{,}9\%$        $0{,}33$                $20$               $10$              $13$
  `time_in_hospital`          $14$        $5{,}8\%$     $2{,}6\%$        $2{,}19$                $5$                $11$              $21$
  `num_medications`           $75$        $8{,}1\%$     $3{,}5\%$        $2{,}31$                $2$                $12$              $30$
  `num_lab_procedures`        $114$       $9{,}2\%$     $3{,}0\%$    $\mathbf{3{,}03}$       $\mathbf{1}$           $13$              $31$

  : Participação na importância total por variável original (agregando
  as colunas One-Hot) e postos entre as $42$ variáveis. "Valores":
  valores distintos no Treino. Razão $=$ MDI~RF~/MDA~RF~; razão $> 1$
  indica que o MDI superestima a variável.
:::

**MDI vs. MDA (Fig. [2](#fig:mdi_mda_pdp_beta){reference-type="ref"
reference="fig:mdi_mda_pdp_beta"}a--b e
Tabela [4](#tab:mdi_mda){reference-type="ref"
reference="tab:mdi_mda"}):** a importância por impureza da RF elege
`num_lab_procedures` ($114$ valores distintos) e `num_medications`
($75$) como as duas variáveis mais importantes. Pela permutação no
Teste, elas caem para os postos $13$ e $12$, com o MDI inflando sua
participação em $3{,}0\times$ e $2{,}3\times$. É o viés conhecido do MDI
a favor de variáveis com muitos pontos de corte
candidatos [@strobl2007bias]: medido no Treino, ele premia divisões que
apenas ajustam ruído. A variável realmente dominante, `number_inpatient`
(queda de $0{,}025$ no ROC-AUC quando permutada, sozinha $18\%$ da MDA
do Campeão), fica só em $8^{\circ}$ no MDI da RF, com razão $0{,}24$,
porque poucos cortes (`0` vs. $\geq$`1`) já capturam quase toda a sua
informação. `time_in_hospital` também é inflado ($2{,}2\times$) mesmo
tendo só $14$ valores, o que sugere que a correlação com
`num_medications` e `num_lab_procedures` também reduz sua MDA. Os
rankings por árvores concordam entre si (Spearman $0{,}79$ entre MDI e
MDA na RF; $0{,}90$ entre ganho e MDA no GB). A contagem de *splits* do
LightGBM é ainda mais enviesada que o ganho: `num_lab_procedures` recebe
$12{,}7\%$ dos *splits* contra $4{,}1\%$ da MDA.

**Dependência parcial
(Fig. [2](#fig:mdi_mda_pdp_beta){reference-type="ref"
reference="fig:mdi_mda_pdp_beta"}c--e):** o PDP de `number_inpatient`
reproduz a **saturação não-linear** da
Fig. [\[fig:sanidade_dados\]](#fig:sanidade_dados){reference-type="ref"
reference="fig:sanidade_dados"}b. A probabilidade média sobe de $0{,}39$
(nenhuma internação prévia) para $0{,}52$, $0{,}61$, $0{,}69$ e $0{,}78$
com $1$ a $4$ internações e estabiliza em $0{,}81$ a partir de $5$. Para
`age_years`, a relação é em **U invertido**: $\approx 0{,}36$ até $35$
anos, pico de $\approx 0{,}44$ aos $75$--$85$ e queda para $0{,}39$ aos
$95$. Um único coeficiente linear não representa essa forma, e de fato a
idade é a $3^{a}$ variável na MDA do Campeão, mas só a $22^{a}$ em
$|\hat\beta|$. Já a **interação HbA1c $\times$ `change`** da
Fig. [\[fig:sanidade_dados\]](#fig:sanidade_dados){reference-type="ref"
reference="fig:sanidade_dados"}c **não** aparece no modelo. Nas taxas
brutas do Treino, mudar a medicação eleva a readmissão em $+7{,}7$
p.p. sob HbA1c normal ($33{,}2\%$ vs. $40{,}9\%$), mas a dependência
parcial muda menos de $0{,}6$ p.p. entre `change` $=$ `No` e `Ch` em
todos os níveis de HbA1c. Mantidas as demais variáveis, o efeito
desaparece, o que indica que a associação bruta era sobretudo confundida
por outras covariáveis do prontuário (carga de medicação e de
internações). O que permanece é um efeito principal do exame: ter HbA1c
medido e normal ou $>7$ reduz a probabilidade parcial em $\approx 4{,}5$
p.p. em relação a não medir. Essas leituras descrevem o modelo, não
efeitos causais.

**Contraste com os coeficientes $\boldsymbol{\beta}$
(Fig. [2](#fig:mdi_mda_pdp_beta){reference-type="ref"
reference="fig:mdi_mda_pdp_beta"}f):** no nível da variável, Logística e
*Ensemble* concordam parcialmente (Spearman $0{,}62$ entre $|\hat\beta|$
do Lasso e a MDA do Campeão; $0{,}42$ com o Ridge). Todas as variáveis
dos $12$ maiores $|\hat\beta_j|$ do Lasso estão entre as $10$ de maior
MDA. A ordem, porém, diverge, e o detalhe dos coeficientes revela um
problema de explicabilidade clínica. O maior coeficiente,
`admission_source_id_ID_20` ($\hat\beta = +0{,}52$, *odds ratio*
$1{,}68$), é o código administrativo *"Not Mapped"*; o segundo,
`admission_type_id_ID_6` ($+0{,}48$; OR $1{,}62$), é *"NULL"*; e
`discharge_disposition_id_ID_25` ($-0{,}26$) é outro *"Not Mapped"*. Os
coeficientes clinicamente legíveis vêm depois: transferência de outro
hospital ($-0{,}37$), alta para reabilitação ($+0{,}32$), uso de
antidiabéticos ($+0{,}30$) e `number_inpatient` ($+0{,}28$ por
desvio-padrão; OR $1{,}33$). Os coeficientes são, portanto,
"interpretáveis" apenas na forma. Parte do poder preditivo linear vem de
artefatos de registro, e a variável mais importante (`number_inpatient`)
aparece só em $5^{\circ}$ lugar, pois sua relação saturante é mal
aproximada por uma reta. (Para variáveis numéricas, $|\hat\beta|$ mede
efeito por desvio-padrão; para *dummies*, efeito de $0 \to 1$; as
escalas não são estritamente comparáveis.)

## *Trade-off*: Desempenho, Explicabilidade e Custo Computacional {#subsec:tradeoff}

::: {#tab:tradeoff}
  **Modelo**                  **ROC-AUC**                      **ECE**                       **R\$/pac.**       **Treino (s)**   **$\mu$s/pac.**  **Explicabilidade**
  ----------------------- -------------------- ---------------------------------------- ---------------------- ---------------- ----------------- ----------------------------------------------------------------------
  Logística $L_2$              $0{,}641$            $0{,}013 \rightarrow 0{,}013$            $3.713{,}7$           $0{,}8$           $0{,}3$      Global ($\boldsymbol{\beta}$, OR), mas dominada por códigos ausentes
  CART podada                  $0{,}630$            $0{,}018 \rightarrow 0{,}013$            $3.715{,}1$           $0{,}6$           $0{,}3$      Regras legíveis ($64$ folhas)
  MLP (ReLU)                   $0{,}654$            $0{,}045 \rightarrow 0{,}012$            $3.711{,}9$           $3{,}9$           $1{,}0$      Só pós-hoc (MDA/PDP)
  Random Forest                $0{,}657$            $0{,}023 \rightarrow 0{,}015$            $3.710{,}9$           $8{,}2$          $32{,}8$      MDI enviesado; MDA/PDP
  **Gradient Boosting**    $\mathbf{0{,}660}$   $\mathbf{0{,}010} \rightarrow 0{,}013$   $\mathbf{3.709{,}0}$      $0{,}9$           $6{,}2$      Ganho, MDA e PDP coerentes

  : *Trade-off* no Teste. Custo com cada modelo calibrado por Platt (na
  Validação) e decidido em $\tau^*_{\text{teórico}} = 0{,}208$ (cenário
  central). ECE antes $\rightarrow$ depois de Platt. Referência:
  intervir em todos custa $\text{R\$ } 3.715{,}5$.
:::

A Tabela [5](#tab:tradeoff){reference-type="ref"
reference="tab:tradeoff"} resume o *trade-off*. O Gradient Boosting é o
melhor ao mesmo tempo em discriminação, calibração nativa e custo
hospitalar, e ainda é rápido: treina $9\times$ mais rápido que a RF e
prediz $5\times$ mais rápido. O preço é a explicabilidade, que passa a
depender de ferramentas pós-hoc. Neste problema, porém, elas se
mostraram consistentes entre si (MDA, ganho e PDP apontam as mesmas
variáveis e reproduzem a saturação clínica esperada), enquanto a
transparência "nativa" da Logística é ilusória, porque apoiada em
códigos de dado ausente. O ganho econômico do Campeão sobre a Logística
é pequeno no cenário central ($\text{R\$ } 4{,}7$ por paciente, ou
$\text{R\$ } 4{,}7$ mil por $1.000$ pacientes). Ele cresce nos cenários
em que $\tau^*$ cai no meio da distribuição de risco, onde a capacidade
de ordenar pacientes passa a valer mais. A lição principal desta seção é
que **a escolha do limiar pesa muito mais que a escolha do modelo**:
entre o pior e o melhor modelo em $\tau^*$, a diferença é de
$\text{R\$ } 6$ por paciente; entre $\tau = 0{,}50$ e $\tau^*$ no mesmo
modelo, de $\text{R\$ } 199$.
