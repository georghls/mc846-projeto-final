# Modelagem, Teste de *Ensembles* e Decomposição Viés-Variância {#sec:modelagem_ensembles}

Esta seção executa o protocolo da
Seção [3](#sec:protocolo_experimental){reference-type="ref"
reference="sec:protocolo_experimental"}: cada configuração de
hiperparâmetros é ajustada no **Treino** ($n = 48.990$) e pontuada na
**Validação** ($n = 10.498$) por ROC-AUC, com o `ColumnTransformer`
ajustado uma única vez em `X_train`. O Teste Independente não participa
de nenhuma decisão desta seção. Todo o código está em `src/models.py`
(*tuning*, seleção e contrato de entrega) e `src/ensembles_analysis.py`
(análise mecanística), com `RANDOM_SEED = 42`.

## Modelos Base, *Ensembles* e Seleção do Campeão {#subsec:resultados_validacao}

A Tabela [7](#tab:resultados_validacao){reference-type="ref"
reference="tab:resultados_validacao"} consolida o desempenho de cada
família na configuração vencedora da busca
(Tabela [6](#tab:protocolo_tuning){reference-type="ref"
reference="tab:protocolo_tuning"}).

::: {#tab:resultados_validacao}
  **Modelo**                  **Configuração selecionada**                                                                  **AUC~treino~**   **ROC-AUC**   **PR-AUC**    **F1**   **Brier**   **Log-Loss**   **Treino (s)**
  --------------------------- -------------------------------------------------------------------------------------------- ----------------- ------------- ------------ -------- ----------- -------------- ----------------
  Baseline majoritário        $\hat{p} \equiv 0{,}4074$                                                                         $0{,}500$       $0{,}500$     $0{,}407$   $0{,}000$   $0{,}2414$     $0{,}676$         $<0{,}01$
  Logística Ridge ($L_2$)     $C = 0{,}1$; `lbfgs` ($83$ iter.)                                                                 $0{,}647$       $0{,}651$     $0{,}554$   $0{,}384$   $0{,}2251$     $0{,}641$         $0{,}8$
  Logística Lasso ($L_1$)     $C = 0{,}1$; `liblinear` ($30$ iter.); $83/158$ $\beta_j \neq 0$                                  $0{,}646$       $0{,}651$     $0{,}553$   $0{,}376$   $0{,}2252$     $0{,}642$         $4{,}7$
  CART irrestrita             profundidade $51$; $12.705$ folhas                                                                $1{,}000$       $0{,}540$     $0{,}429$   $0{,}457$   $0{,}4451$     $15{,}37$         $1{,}1$
  CART podada                 Gini; `min_samples_leaf=100`; `ccp_alpha=1e-4` (prof. $13$, $64$ folhas)                           $0{,}644$       $0{,}635$     $0{,}533$   $0{,}429$   $0{,}2280$     $0{,}648$         $0{,}6$
  MLP (ReLU)                  $(64, 32)$; $\alpha = 10^{-2}$; `lr=3e-3`; *early stop* em $16$ épocas                            $0{,}682$       $0{,}671$     $0{,}574$   $0{,}408$   $0{,}2223$     $0{,}636$         $3{,}9$
  Random Forest               $M = 300$; prof. $\infty$; `min_samples_leaf=5`; `max_features=sqrt`                              $0{,}910$       $0{,}671$     $0{,}572$   $0{,}398$   $0{,}2223$     $0{,}635$         $8{,}2$
  **Gradient Boosting**       $M = 300$; $\eta = 0{,}1$; prof. $4$ ($16$ folhas); `min_child=100`; `subsample=0,8`             $0{,}706$   **$0{,}676$** **$0{,}577$**   $0{,}457$  **$0{,}2197$** **$0{,}629$**      $0{,}9$

  : Desempenho na Validação ($n = 10.498$) das configurações
  vencedoras. F1 no limiar de referência $\tau = 0{,}50$. Tempos de
  treino com 2 núcleos de CPU.
:::

**Família 1 (Logística):** Ridge e Lasso convergem a $\text{AUC} = 0{,}651$, com
*gap* treino--validação **negativo** ($-0{,}004$), assinatura clássica
de *underfitting* estrutural. O diagnóstico de *solvers* em $C = 0{,}1$
mostrou que `lbfgs` ($L_2$) e `liblinear` ($L_1$) convergem em $83$ e
$30$ iterações, enquanto o `saga` exige $580$ iterações ($52$ s) no
Lasso e **não converge** em `max_iter=1000` no Ridge ($87$ s), apesar da
padronização prévia. Por isso adotamos `liblinear` para $L_1$. O Lasso
zera $75$ dos $158$ coeficientes sem perda de AUC, e os
$\boldsymbol{\beta}$ padronizados ficam preservados para a Seção 5.
**Família 2 (CART):** a árvore irrestrita memoriza o Treino
($\text{AUC} = 1{,}000$) e cai a $0{,}540$ na Validação. A poda
(`min_samples_leaf=100`, `ccp_alpha`) limita a árvore a $64$ folhas e
recupera $+0{,}096$ de AUC. **Família 3 (MLP):** a rede $(64, 32)$ com
*weight decay* $\alpha = 10^{-2}$ interrompe o treino em $16$ épocas
(*early stopping*), sem avisos de convergência, e atinge
$\text{AUC} = 0{,}671$. É o melhor modelo base, contrariando a
adequação *a priori* "menos adequada" da
Tabela [3](#tab:adequacao_familias){reference-type="ref"
reference="tab:adequacao_familias"}.

**Seleção do Campeão:** pelo critério oficial (argmax de ROC-AUC na
Validação entre os seis modelos elegíveis, com desempate pelo menor
Log-Loss), o **Gradient Boosting (LightGBM)** é o **Modelo Campeão**.
Ele também lidera PR-AUC, Brier e Log-Loss; em F1 ($\tau = 0{,}50$) empata
com a CART irrestrita ($0{,}4574$ vs. $0{,}4566$). A escolha foi congelada
antes de qualquer predição sobre o Teste Independente. Como a
Validação serviu tanto ao *tuning* quanto à seleção, as métricas da
Tabela [7](#tab:resultados_validacao){reference-type="ref"
reference="tab:resultados_validacao"} carregam leve viés otimista; a
estimativa não enviesada é a do Teste (Seção 5).

## Curvas de Validação e Sensibilidade dos *Ensembles* {#subsec:curvas_sensibilidade}

<figure id="fig:curvas_ensembles" data-latex-placement="!ht">
<img src="./fig2_curvas_validacao_ensembles.png" style="width:100%" />
<figcaption>ROC-AUC de Treino (tracejado) e Validação (contínuo).
(a) Logística em função de <span class="math inline"><em>C</em></span>;
(b) CART em função de <code>max_depth</code>; (c) curvas de
aprendizado; (d) número de árvores <span
class="math inline"><em>M</em></span>; (e) profundidade máxima nos
<em>Ensembles</em>; (f) interação <span
class="math inline"><em>M</em> × <em>η</em></span> no Gradient
Boosting.</figcaption>
</figure>

**Viés vs. variância nos modelos base
(Fig. [2](#fig:curvas_ensembles){reference-type="ref"
reference="fig:curvas_ensembles"}a--c):** na Logística, as curvas de
treino e validação permanecem coladas e estabilizam em
$\text{AUC} \approx 0{,}650$ para todo $C \ge 0{,}03$. Reduzir $\lambda$
não acrescenta capacidade útil. Na curva de aprendizado
(Fig. [2](#fig:curvas_ensembles){reference-type="ref"
reference="fig:curvas_ensembles"}c), a Logística já satura com
$\sim 10$ mil pacientes ($0{,}644 \to 0{,}651$ ao quintuplicar $n$),
enquanto o Gradient Boosting ainda cresce em $n = 48.990$
($0{,}614 \to 0{,}676$). É o comportamento esperado de um modelo
limitado por viés de aproximação. A CART irrestrita
(Fig. [2](#fig:curvas_ensembles){reference-type="ref"
reference="fig:curvas_ensembles"}b) exibe o padrão oposto: o AUC de
treino sobe monotonicamente com a profundidade
($0{,}547$ com profundidade $1$ até $1{,}000$), o de validação atinge o máximo em
$\text{max\_depth} = 6$ ($0{,}627$) e colapsa a $0{,}540$. Mais dados
não corrigem o problema, pois a validação fica em $\approx 0{,}54$ em
todos os tamanhos de amostra.

**Random Forest (Fig. [2](#fig:curvas_ensembles){reference-type="ref"
reference="fig:curvas_ensembles"}d--e):** uma árvore isolada da floresta
tem $\text{AUC} = 0{,}569 \pm 0{,}006$. A média cumulativa sobe a
$0{,}642$ ($M = 10$), $0{,}668$ ($M = 100$) e estabiliza em $0{,}671$
para $M \ge 200$. A RF melhora monotonicamente com a profundidade, com
ótimo em árvores **irrestritas** ($\text{max\_depth} = \infty$), apesar
de $\text{AUC}_{\text{treino}} = 0{,}91$. A RF opera com
estimadores-base de **baixo viés e alta variância** e delega à média o
controle da variância. **Gradient Boosting
(Fig. [2](#fig:curvas_ensembles){reference-type="ref"
reference="fig:curvas_ensembles"}e--f):** o comportamento é o inverso.
O ótimo está em árvores **rasas** (profundidade $4$, $0{,}676$), e
árvores mais profundas pioram a validação ($0{,}662$ com profundidade
$10$) enquanto o treino dispara ($0{,}857$). Com *stumps*
(profundidade $1$), o modelo é aditivo e chega a apenas $0{,}654$,
próximo da Logística ($0{,}651$). Com $M$ e $\eta$ fixos, isso sugere
que o ganho vem de **interações de ordem $2$--$4$**, e não de
não-linearidades marginais, o que é coerente com a
Fig. [1](#fig:sanidade_dados){reference-type="ref"
reference="fig:sanidade_dados"}c. Quanto a $M \times \eta$, taxas
menores exigem mais árvores e atingem picos ligeiramente maiores:
$\eta = 0{,}3$ (fora do protocolo) culmina em $M = 75$ ($0{,}671$) e
degrada para $0{,}648$ em $M = 1.000$; $\eta = 0{,}1$ culmina em
$M = 300$; $\eta = 0{,}05$ alcança $0{,}677$ em $M = 800$, fora da
grade oficial ($M \le 500$). Não reabrimos a busca com base nessa
curva, para não sobreajustar a Validação; a diferença ($+0{,}0015$)
está dentro do ruído amostral (Seção 4.3).

## Decomposição Empírica Viés-Variância e Confronto com a Hipótese {#subsec:decomposicao_empirica}

Para medir diretamente os termos da
Eq. [\[eq:vies_variancia\]](#eq:vies_variancia){reference-type="ref"
reference="eq:vies_variancia"}, cada modelo foi reajustado em $B = 10$
réplicas $\mathcal{D}_b$ do Treino e avaliado na Validação. Usamos
subamostras **sem reposição** de $63{,}2\%$, porque o *bootstrap* com
reposição contamina o *early stopping* do MLP com pacientes duplicados.
Sob perda quadrática (Brier), para cada $\mathbf{x}_i$,
$\mathbb{E}_{\mathcal{D}}[(y_i - \hat{f}_{\mathcal{D}})^2] = (y_i - \bar{f})^2 + \text{Var}_{\mathcal{D}}[\hat{f}_{\mathcal{D}}]$,
com $\bar{f} = B^{-1}\sum_b \hat{f}_{\mathcal{D}_b}$. O primeiro termo
mede **Viés² + Ruído**. Como o ruído $\sigma_\varepsilon^2$ é o mesmo
para todos os modelos nos mesmos pacientes, as diferenças entre modelos
nessa coluna são diferenças de **Viés²**. Removemos de
$(y_i - \bar{f})^2$ a parcela $\sigma^2/B$ devida ao $B$ finito
(Fig. [3](#fig:vies_variancia){reference-type="ref"
reference="fig:vies_variancia"}a).

<figure id="fig:vies_variancia" data-latex-placement="!ht">
<img src="./fig2b_decomposicao_vies_variancia.png" style="width:100%" />
<figcaption>(a) Decomposição do Brier esperado na Validação (<span
class="math inline"><em>B</em> = 10</span> réplicas do Treino). (b)
Componentes de <span
class="math inline">Var(<em>f̄</em><sub>RF</sub>)</span> estimados com
<span class="math inline"><em>B</em> = 8</span> florestas de <span
class="math inline"><em>M</em> = 100</span> árvores por valor de
<code>max_features</code>.</figcaption>
</figure>

::: {#tab:vies_variancia}
  **Modelo**                  **Viés² + Ruído**   **Variância**   $\mathbb{E}_{\mathcal{D}}[\text{Brier}]$   **AUC ($\pm$ dp entre réplicas)**
  -------------------------- ------------------- --------------- ------------------------------------------ -----------------------------------
  Logística Ridge ($L_2$)         $0{,}2251$        $0{,}0002$                  $0{,}2253$                       $0{,}650 \pm 0{,}001$
  CART irrestrita                 $0{,}2260$      **$0{,}2210$**                $0{,}4470$                       $0{,}540 \pm 0{,}004$
  CART podada                     $0{,}2255$        $0{,}0042$                  $0{,}2297$                       $0{,}629 \pm 0{,}003$
  MLP (ReLU)                      $0{,}2199$        $0{,}0033$                  $0{,}2232$                       $0{,}661 \pm 0{,}003$
  Random Forest                   $0{,}2227$        $0{,}0005$                  $0{,}2232$                       $0{,}666 \pm 0{,}001$
  Gradient Boosting             **$0{,}2190$**      $0{,}0016$                **$0{,}2207$**                     $0{,}671 \pm 0{,}001$

  : Decomposição empírica Viés-Variância na Validação. Referência: o
  Brier do baseline majoritário é $0{,}2414$.
:::

**Leitura mecanística:** (i) A CART irrestrita e a podada têm
**Viés² + Ruído praticamente idênticos** ($0{,}2260$ vs. $0{,}2255$).
Os $+0{,}217$ de Brier da árvore profunda são **variância pura**, o que
confirma a Hipótese (1) da Seção 2.3. (ii) A Logística tem a menor
variância ($0{,}0002$), mas Viés² + Ruído no mesmo patamar da
CART podada. A diferença em relação ao Gradient Boosting
($0{,}2251 - 0{,}2190 = 0{,}0061$) é **viés de aproximação** que a
forma log-linear não alcança. (iii) A **Random Forest** derruba a
variância das árvores profundas de $0{,}221$ para $0{,}0005$
($-99{,}8\%$), com Viés² praticamente inalterado: é **redução de
variância**. (iv) O **Gradient Boosting** tem variância **três vezes
maior** que a RF ($0{,}0016$ vs. $0{,}0005$), mas obtém o menor
Viés² + Ruído de todos ($0{,}2190$). O ganho sobre a RF vem de
**redução sequencial de viés** nos pseudo-resíduos, exatamente o
mecanismo previsto. (v) O MLP atinge viés próximo ao do Boosting
($0{,}2199$), mas paga com uma variância seis vezes maior que a da RF,
o que reflete a superfície não-convexa e a sensibilidade à amostra.

**Correlação inter-árvores $\rho$
(Fig. [3](#fig:vies_variancia){reference-type="ref"
reference="fig:vies_variancia"}b):** resolvendo
$\text{Var}(\bar{f}_{\text{RF}}) = \rho\sigma^2 + \frac{1-\rho}{M}\sigma^2$
para $\rho$, obtivemos uma relação monotônica com `max_features`:
$\rho = 0{,}006$ (`sqrt`, $12$ atributos por corte) até $0{,}016$
($158$ atributos, isto é, *bagging* puro). Restringir os candidatos
também reduz a variância de cada árvore ($\sigma^2$: $0{,}116 \to 0{,}056$)
e eleva o AUC ($0{,}650 \to 0{,}664$), o que justifica a escolha de
`sqrt` na busca. Com $\rho = 0{,}006$, $\sigma^2 = 0{,}056$ e $M = 300$,
a fórmula prevê $\text{Var}(\bar{f}_{\text{RF}}) = 0{,}00034 + 0{,}00018 = 0{,}00053$,
**praticamente idêntico** à variância medida de forma independente na
Tabela [8](#tab:vies_variancia){reference-type="ref"
reference="tab:vies_variancia"} ($0{,}00053$). Como o termo $\rho\sigma^2$ já
responde por dois terços da variância residual, aumentar $M$ além de
$\sim 200$ não traz ganho
(Fig. [2](#fig:curvas_ensembles){reference-type="ref"
reference="fig:curvas_ensembles"}d). A RF chegou ao seu **teto de
variância**, e o desempenho restante passa a ser limitado por viés.

::: {#tab:falseamento}
  **Comparação pareada na Validação**             $\Delta$**ROC-AUC**     **IC $95\%$ (*bootstrap*, $2.000$ reamostras)**   **Conclusão**
  ---------------------------------------------- --------------------- ------------------------------------------------- --------------------------------------
  Cenário A: Gradient Boosting $-$ Logística $L_2$       $+0{,}0247$                  $[+0{,}0189;\ +0{,}0303]$                  Ensemble superior (A não ocorre)
  Cenário A: Random Forest $-$ Logística $L_2$           $+0{,}0199$                  $[+0{,}0140;\ +0{,}0255]$                  Ensemble superior (A não ocorre)
  Cenário B: Gradient Boosting $-$ Random Forest         $+0{,}0047$                  $[-0{,}0000;\ +0{,}0094]$                  RF não supera GB (B não ocorre)
  Gradient Boosting $-$ MLP                              $+0{,}0050$                  $[-0{,}0001;\ +0{,}0100]$                  Não significativo
  Random Forest $-$ MLP                                  $+0{,}0003$                  $[-0{,}0048;\ +0{,}0052]$                  Empate
  Random Forest $-$ CART podada                          $+0{,}0354$                  $[+0{,}0283;\ +0{,}0424]$                  Bagging superior

  : Critérios de falseamento da Seção 2.3 avaliados na Validação
  (*bootstrap* pareado de pacientes). Os resultados com $L_1$ são
  equivalentes aos com $L_2$ ($+0{,}0249$ e $+0{,}0202$).
:::

**Confronto com a Hipótese Prévia
(Tabela [9](#tab:falseamento){reference-type="ref"
reference="tab:falseamento"}):** na Validação, **nenhum dos dois
cenários de falseamento ocorre**. Ambos os *Ensembles* superam a
Logística com IC disjunto de zero (Cenário A refutado), e a RF não
supera o Gradient Boosting (Cenário B não verificado; a vantagem do GB,
$+0{,}0047$, está no limite da significância). A **Previsão central é
apenas parcialmente confirmada**: os *Ensembles* superam com folga a
Logística e a CART, mas **não se distinguem estatisticamente do MLP
regularizado**. O MLP alcança viés comparável ao do Boosting, ao custo
de mais variância e de menor estabilidade entre réplicas
(Tabela [8](#tab:vies_variancia){reference-type="ref"
reference="tab:vies_variancia"}). O teto observado
($\text{AUC} \approx 0{,}676$) fica no limite inferior da faixa de
Bayes estimada *a priori* ($0{,}68$--$0{,}72$). As reduções de Brier
são pequenas frente ao baseline ($0{,}2414 \to 0{,}2197$), o que
corrobora o **alto ruído irredutível** como fator dominante do
problema. A verificação definitiva dos dois cenários fica para o Teste
Independente (Seção 5).

## Custo Computacional e Contrato de Entrega para a Seção 5 {#subsec:contrato_secao5}

O Campeão também domina no custo: o LightGBM treina em $0{,}9$ s contra
$8{,}2$ s da RF e prediz em $6{,}2\ \mu$s por paciente contra
$32{,}8\ \mu$s da RF, que precisa percorrer $300$ árvores profundas.
O MLP e a Logística predizem em $1{,}0$ e $0{,}3\ \mu$s por paciente,
respectivamente. Para a Seção 5, `src/models.py` expõe
`run_modeling()` e `load_modeling_artifacts()`, que devolvem um objeto
`ModelingArtifacts` com: (i) os `Pipeline` (pré-processador → modelo)
**ajustados somente no Treino** para todos os modelos, incluindo
Logística $L_1$/$L_2$ e o Campeão (`champion_key = "gradient_boosting"`);
(ii) as probabilidades na **Validação**, para a pós-calibração e a
escolha de $\tau^*$ sem *leakage*, e no **Teste Independente**, geradas
somente depois de congelada a seleção; (iii) `get_logistic_coefficients()`
($\boldsymbol{\beta}$ e *odds ratios*) e `get_native_importances()`
(MDI da CART/RF, ganho e *splits* do LightGBM), indexados pelos $158$
nomes de `get_feature_names_out()`; e (iv) uma tabela de tempos de
treino e inferência. Nenhum modelo foi reajustado em Treino +
Validação, preservando a Validação como conjunto de calibração.
