# Detecção de Fraude em Cartão de Crédito com Python, Scikit-Learn, XGBoost e SHAP

Projeto completo de Ciência de Dados e Machine Learning para detectar fraudes em transações reais de cartão de crédito — um problema de **desbalanceamento extremo**, em que apenas **0,1727% das transações são fraudulentas** e a acurácia tradicional engana.

---

## 🎯 1. O Problema e Por que o Desbalanceamento Muda a Avaliação

A base pública contém **284.807 transações** reais anonimizadas, das quais **284.315 (99,8273%) são normais** e apenas **492 (0,1727%) são fraudes**.

Nesse cenário, um modelo trivial (`DummyClassifier` que sempre prevê `0 - Normal`) atinge **99,83% de acurácia**, mas captura **0,00% das fraudes** (`Recall = 0,0000`). Por isso, abandonamos a acurácia e avaliamos o desempenho diretamente sobre a **classe `1 - Fraude`**:

- **Recall (Revocação):** proporção das fraudes reais detectadas (`TP / (TP + FN)`). É a métrica prioritária, pois uma fraude não detectada gera perda financeira direta.
- **Precision (Precisão):** proporção dos alertas emitidos que realmente são fraudes (`TP / (TP + FP)`). Controla falsos bloqueios e o volume de revisões manuais.
- **F1-Score:** média harmônica entre Precision e Recall.
- **Curva Precision-Recall (PR-AUC):** muito mais informativa que a **Curva ROC** em bases desbalanceadas, pois a ROC dilui milhares de falsos positivos no volume gigante de transações legítimas (`ROC-AUC > 0,96` até mesmo em modelos com Precisão de 5%).

---

## 🧹 2. Preparação dos Dados

Todo o pré-processamento foi estruturado para evitar qualquer vazamento de dados (*data leakage*):

1. **Carga direta via URL pública:** leitura direta com `pd.read_csv` a partir do link `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv` (sem versionar o CSV no repositório).
2. **Remoção de duplicatas exatas:** eliminadas **1.081 linhas duplicadas**, restando **283.726 transações** (impedindo que registros idênticos apareçam simultaneamente no treino e no teste).
3. **Transformação logarítmica com `np.log1p`:** criação de `Amount_log = np.log1p(Amount)` em substituição a `Amount` bruto, reduzindo a assimetria (*skewness*) de **16,98** para **0,16**.
4. **Divisão estratificada (`stratify=y`, 80/20):**
   - **Treino:** 226.980 transações (**378 fraudes**, `0,1665%`);
   - **Teste:** 56.746 transações (**95 fraudes**, `0,1674%`).
5. **Padronização dentro de `Pipeline`:** `StandardScaler` aplicado via `ColumnTransformer` apenas sobre `Time` e `Amount_log` (mantendo `V1`–`V28`, que já passaram por PCA, sem alteração e preservando os nomes das colunas com `set_output(transform='pandas')`).

---

## 📊 3. Comparação entre Modelos (Classe Fraude)

### 3.1 Modelos Base em `Pipeline` (Limiar padrão = `0,50`)

| Modelo | Recall (Fraude) | Precision (Fraude) | F1-Score (Fraude) | PR-AUC | ROC-AUC | TP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística** (`class_weight='balanced'`) | **0,8737** | 0,0554 | 0,1041 | 0,6770 | 0,9626 | 83 | 1.416 | 12 |
| **XGBoost** (`scale_pos_weight=599,48`) | **0,8000** | 0,6972 | 0,7451 | **0,8056** | 0,9751 | 76 | 33 | 19 |
| **Random Forest** (`class_weight='balanced'`) | **0,7474** | **0,8659** | **0,8023** | 0,7996 | **0,9766** | 71 | 11 | 24 |

- A **Regressão Logística** atinge o maior Recall inicial (`87,37%`), mas ao custo de **1.416 falsos alarmes** (`Precision = 5,54%`).
- **XGBoost** e **Random Forest** entregam **PR-AUC ~0,80**, equilibrando alta captura de fraudes com dezenas de falsos positivos em vez de milhares.

### 3.2 Experimento Extra: Undersampling vs. Oversampling (SMOTE) vs. Pesos de Classe

Testando na prática dentro de `imblearn.pipeline.Pipeline` (sem vazar dados reamostrados para o teste):

| Experimento | Recall (Fraude) | Precision (Fraude) | F1-Score (Fraude) | PR-AUC | TP | FP | FN |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **RF + RandomUnderSampler** | **0,8737** | 0,0843 | 0,1537 | 0,7042 | 83 | 902 | 12 |
| **LogReg + SMOTE** | 0,8737 | 0,0528 | 0,0996 | 0,6829 | 83 | 1.489 | 12 |
| **LogReg + class_weight='balanced'** | 0,8737 | 0,0554 | 0,1041 | 0,6770 | 83 | 1.416 | 12 |
| **LogReg + RandomUnderSampler** | 0,8737 | 0,0519 | 0,0979 | 0,6194 | 83 | 1.517 | 12 |
| **RF + SMOTE (`ratio=0.2`)** | 0,7789 | 0,8043 | **0,7914** | **0,8063** | 74 | 18 | 21 |
| **RF + class_weight='balanced'** | 0,7579 | **0,8090** | 0,7826 | 0,7805 | 72 | 17 | 23 |

O *undersampling* maximizou o Recall do Random Forest (`0,8737`), mas derrubou a Precisão para `0,0843` (`902` FPs) por descartar grande parte dos exemplos legítimos. Já o **SMOTE (`ratio=0.2`)** melhorou Recall, F1 e PR-AUC do Random Forest frente ao `class_weight='balanced'`.

---

## 🎛️ 4. Tuning com `GridSearchCV`, Limiar de Decisão e Explicabilidade com SHAP

### 4.1 `GridSearchCV` (escolhendo pelo Recall) e Ajuste de Limiar (`0,50 -> 0,30` e OOF)

Otimizamos o `Pipeline` do **XGBoost** com `GridSearchCV(..., scoring='recall', cv=StratifiedKFold(3))`, obtendo os melhores hiperparâmetros:
`learning_rate=0.05`, `max_depth=3`, `min_child_weight=5` (**Recall médio de CV = `0,8757`**).

Em seguida, comparamos o efeito do limiar de decisão no conjunto de teste (com simulação de custo `FN = R$ 200,00` e `FP = R$ 10,00`):

| Limiar | Recall (Fraude) | Precision (Fraude) | F1-Score (Fraude) | TP | FP | FN | Custo Estimado Teste |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0,30** | **0,8526** | 0,1092 | 0,1935 | 81 | 661 | 14 | R$ 9.410,00 |
| **0,50** | **0,8526** | 0,2334 | 0,3665 | 81 | 266 | 14 | R$ 5.460,00 |
| **0,80 (OOF ótimo)** | 0,8105 | **0,5238** | **0,6364** | 77 | **70** | 18 | **R$ 4.300,00** |

**Por que o limiar `0,80` foi escolhido como padrão operacional?**
Como o XGBoost já foi treinado com `scale_pos_weight = 599,48` e árvores rasas (`max_depth=3`), as probabilidades previstas já ficam deslocadas para cima. Baixar o limiar de `0,50` para `0,30` manteve o mesmo número de fraudes detectadas (`81` TPs), porém mais que dobrou os falsos alarmes (`266` para `661` FPs). A calibração **Out-of-Fold (OOF)** no conjunto de treino (com restrição `Precision >= 0,50`) selecionou o limiar **`0,80`**, reduzindo os falsos positivos em **73,7%** frente a `0,50` e atingindo o **menor custo operacional (`R$ 4.300,00`)** com `Recall = 81,05%` e `F1 = 0,6364`.

### 4.2 O que o SHAP mostrou

Aplicamos `shap.TreeExplainer` sobre uma amostra estratificada do teste (**todas as 95 fraudes reais + 2.000 transações normais**):
- **Principais variáveis globais (`Mean |SHAP|`):** **`V14`** (`1,5411`), **`V4`** (`1,0706`), **`V12`** (`0,6402`), **`V10`** (`0,5804`), **`V11`** (`0,3946`), **`V8`** (`0,3336`), **`V19`** (`0,2850`), **`V3`** (`0,2662`), **`V26`** (`0,1805`) e **`V28`** (`0,1754`).
- **Interpretação direcional (`beeswarm`):** valores muito negativos em `V14`, `V12`, `V10` e `V3`, combinados com valores elevados de `V4` e `V11`, empurram fortemente a previsão para **Fraude**.
- **Explicação local (`waterfall`):** auditamos transações individuais mostrando como a soma das contribuições leva a probabilidade de uma fraude real a `0,9989` e de uma transação normal a `0,0076`.

---

## 🔄 5. O que Mudei em Relação ao que a Expert Fez

1. **Remoção de duplicatas exatas (`1.081` linhas):** evita vazamento de transações idênticas entre treino e teste antes do `train_test_split(..., stratify=y)`.
2. **`ColumnTransformer` dentro do `Pipeline`:** em vez de escalonar fora do loop de validação, o `StandardScaler` (em `Time` e `Amount_log`) é encapsulado no `Pipeline`, garantindo ajuste estrito dentro de cada *fold* do `GridSearchCV` e preservando nomes de colunas em DataFrame (`set_output(transform='pandas')`) para o SHAP.
3. **Inclusão de Curva ROC + Curva Precision-Recall lado a lado:** evidenciando visualmente por que a ROC parece otimista demais frente à Precision-Recall.
4. **Experimento prático de reamostragem (`RandomUnderSampler` vs. `SMOTE` vs. `class_weight`):** validado em `imblearn.pipeline.Pipeline` para testar a regra da Expert com números reais.
5. **Calibração Out-of-Fold (OOF) orientada a custo após testar `0,50 -> 0,30`:** demonstramos que, quando o modelo usa `scale_pos_weight` alto, reduzir o limiar para `0,30` pode apenas inflar falsos positivos, enquanto o ajuste OOF encontra o ponto de equilíbrio (`0,80`) sem contaminar o conjunto de teste.

---

## 📁 Estrutura do Repositório

```text
deteccao-fraude-cartao-credito/
├── notebooks/
│   └── 01_deteccao_fraude_cartao.ipynb   # Notebook executado com todas as tabelas e curvas salvas
├── src/
│   ├── __init__.py
│   └── fraud_pipeline.py                 # Versão modular em script Python (CLI)
├── tests/
│   └── test_pipeline.py                  # Testes unitários do pipeline
├── pyproject.toml                        # Configuração do pytest (pythonpath)
├── requirements.txt                      # Dependências Python do projeto
├── .gitignore
└── README.md
```

---

## ⚙️ Como Executar

### Opção A — Localmente (Python 3.10+)

```bash
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
pytest -v
jupyter lab notebooks/01_deteccao_fraude_cartao.ipynb
```

Ou execute a versão modular em linha de comando:

```bash
python -m src.fraud_pipeline
```

### Opção B — Google Colab

Suba o arquivo [`notebooks/01_deteccao_fraude_cartao.ipynb`](notebooks/01_deteccao_fraude_cartao.ipynb) no [Google Colab](https://colab.research.google.com/) e execute todas as células: o dataset é lido automaticamente pelo link público (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`).
