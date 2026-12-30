
# Detecção de Fraudes em Cartões de Crédito

Projeto prático de Ciência de Dados voltado para a detecção de transações fraudulentas em um cenário de **extremo desbalanceamento de classes**, percorrendo todo o pipeline no Google Colab: exploração, preparação, modelagem, avaliação pelas métricas corretas, ajuste de limiar/hiperparâmetros e explicabilidade com **SHAP**.

---

## 1. O Problema e o Desbalanceamento

A base de dados utilizada ([Credit Card Fraud Detection](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)) contém transações reais de cartão de crédito, com as variáveis `V1` a `V28` transformadas por PCA para proteção de privacidade, além de `Time`, `Amount` e a variável alvo `Class` (`0` = normal, `1` = fraude).

O desafio central é o desbalanceamento severo:
* **99,83%** das transações são normais (`Class = 0`).
* Apenas **0,17%** são fraudes (`Class = 1`) — apenas **98 casos** no conjunto de teste.

Por causa disso, a **acurácia engana**: um modelo que classifica todas as transações como normais atinge mais de 99,8% de acurácia, mas deixa passar **100% das fraudes**. Por isso, a avaliação foi focada exclusivamente na **classe 1 (fraude)** usando:
* **Recall (Revocação):** proporção de fraudes reais capturadas pelo modelo.
* **Precisão (Precision):** proporção de alertas de fraude que eram realmente fraudes.
* **F1-Score:** média harmônica entre Precisão e Recall.
* **Curva de Precisão-Recall (AP):** principal métrica visual para dados altamente desbalanceados, já que a Curva ROC pode parecer otimista demais diante da grande quantidade de verdadeiros negativos.

---

## 2. Preparação dos Dados

O dataset é carregado diretamente pela URL pública no notebook (sem versionar o arquivo CSV no repositório, pois ele ultrapassa o limite de 100 MB do GitHub). As etapas de tratamento foram:

1. **Transformação logarítmica (`np.log1p`):** aplicada na coluna `Amount` para criar `Amount_log`, reduzindo a assimetria dos valores monetários sem gerar erro para transações de valor `0`.
2. **Separação estratificada (`stratify=y`):** divisão em treino (80%) e teste (20%), preservando exatamente a proporção de ~0,17% de fraudes em ambos os conjuntos.
3. **Padronização via `Pipeline` (`StandardScaler`):** encapsulada junto ao modelo para evitar vazamento de dados (*data leakage*) e garantir convergência estável (especialmente na Regressão Logística).

---

## 3. Comparação entre os Modelos

Foram treinados e comparados três algoritmos com tratamento de peso para a classe minoritária (`class_weight='balanced'` na Regressão Logística e no Random Forest, e `scale_pos_weight` no XGBoost):

| Modelo | Precision (Fraude) | Recall (Fraude) | F1-Score (Fraude) | AUC (ROC) | AP (Precisão-Recall) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística** | — | — | — | 0,9711 | 0,7113 |
| **Random Forest** | **0,9605** | 0,7449 | 0,8391 | 0,9529 | 0,8543 |
| **XGBoost** | 0,8710 | **0,8265** | **0,8482** | **0,9726** | **0,8791** |

> **Observação:** Tanto o Random Forest quanto o XGBoost atingiram `accuracy = 0,9995`, reforçando que a acurácia sozinha não diferencia o desempenho real. Na Curva ROC, a Regressão Logística parece quase empatada com o XGBoost (`0,9711` vs `0,9726`), mas na **Curva de Precisão-Recall** fica clara a superioridade do **XGBoost (`AP = 0,8791`)**.

---

## 4. Limiar de Decisão e Otimização (`GridSearchCV`)

Levando o **XGBoost** para um `Pipeline` com `StandardScaler`, foram avaliados diferentes limiares de decisão para elevar o **Recall**:

| Limiar | Precision (Fraude) | Recall (Fraude) | F1-Score (Fraude) |
| :---: | :---: | :---: | :---: |
| **0.2** | 0,8218 | 0,8469 | 0,8342 |
| **0.3 (Escolhido)** | **0,8384** | **0,8469** | **0,8426** |
| **0.5 (Padrão)** | 0,8710 | 0,8265 | 0,8482 |
| **0.7** | 0,8901 | 0,8265 | 0,8571 |

* **Limiar escolhido:** **`0.3`**, pois aumentou o Recall de **82,65%** para **84,69%**, mantendo uma Precisão sólida (**83,84%**) e um excelente equilíbrio no F1-Score (**0,8426**).
* **Lição aprendida com o `GridSearchCV`:** ao otimizar hiperparâmetros usando apenas `scoring='recall'` (`learning_rate=0.05`, `max_depth=3`, `n_estimators=100`), o modelo atingiu **92,86% de Recall** no teste (limiar `0.3`), mas a **Precisão despencou para 4,43%** (`F1 = 0,0845`), gerando um volume excessivo de falsos positivos. Isso demonstra na prática o perigo de otimizar uma métrica isoladamente — o **XGBoost padrão no Pipeline com limiar `0.3`** foi o modelo escolhido como solução final.

---

## 5. Explicabilidade com SHAP

A análise global via `shap.plots.beeswarm` (amostra de 500 transações de teste) revelou quais variáveis mais empurram a previsão para fraude (valores positivos no eixo SHAP) ou transação normal (valores negativos):

* **`V14` (maior impacto):** valores baixos aumentam fortemente a probabilidade de fraude.
* **`V4`:** valores altos empurram fortemente a previsão para fraude.
* **`V10` e `V12`:** valores baixos estão fortemente associados a transações fraudulentas.
* **`Amount_log`:** a feature criada a partir da transformação logarítmica do valor apareceu entre as 10 mais importantes do modelo.

---

## 6. O que foi mudado em relação à aula

* **Pipeline aplicado ao XGBoost:** além da Regressão Logística (baseline), o XGBoost foi encapsulado em um `Pipeline` com `StandardScaler` para eliminar vazamento de dados e estruturar o `GridSearchCV`.
* **Comparação expandida de limiares:** além de comparar `0.5` e `0.3`, foram testados os limiares `0.2`, `0.3`, `0.5` e `0.7` para visualizar claramente o *trade-off* entre Precisão e Recall.
* **Análise crítica do `GridSearchCV`:** demonstração prática de como otimizar exclusivamente por `recall` derruba severamente a precisão em produção.

---

## 7. Como executar

1. Abra o notebook (`.ipynb`) no [Google Colab](https://colab.research.google.com/).
2. Execute as células em ordem (**Ambiente de execução > Executar tudo**).
3. O dataset será carregado automaticamente pela URL oficial.
