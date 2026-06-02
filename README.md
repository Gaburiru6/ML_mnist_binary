**Resumo do Experimento — Classificador binário MNIST (5 vs not‑5)**

- **Projeto:** Classificação binária do dígito `5` em MNIST
- **Objetivo:** Comparar 7 classificadores por validação cruzada, selecionar top‑3, afinar (RandomizedSearchCV) e exportar o melhor modelo para uso em uma app Streamlit com canvas desenhável.

**Dados**
- **Fonte:** `fetch_openml('mnist_784')` (MNIST)
- **Formato usado:** vetores 784‑dim (28x28) e rótulo binário: `5` vs `not 5`.

**Modelos comparados**
- GaussianNB
- MLPClassifier (pipeline com `StandardScaler`)
- LinearSVC (ou equivalente, com escala quando aplicável)
- LogisticRegression (pipeline com `StandardScaler`)
- SGDClassifier (pipeline com `StandardScaler`)
- KNeighborsClassifier (pipeline com `StandardScaler`)
- XGBClassifier

**Procedimento**
- Amostragem estratificada para treino/test (configurável em `ml_modelo1.ipynb`).
- Avaliação por `StratifiedKFold` com `cross_val_predict` para obter acurácia CV global por modelo.
- Ranqueamento por acurácia de CV; posterior ranqueamento por diferença absoluta entre CV e acurácia em teste (gap CV–teste).
- Afinamento dos top‑3 por `RandomizedSearchCV` (mesmo `n_iter` e `random_state` para comparação justa).
- Validação final em um segundo split independente (StratifiedShuffleSplit) e export do pipeline vencedor como `joblib`.

**Resultados principais (execução final)**
- **Top‑3 por CV (ordem):** MLP, XGBoost, KNN.
- **Melhor modelo exportado:** MLP pipeline — `artifacts/best_mnist_5_model.joblib`.
- **Indicadores (valores aproximados do run):**
  - melhor CV (MLP): ~0.99055
  - acurácia em teste principal (MLP): ~0.99217
  - acurácia em segundo split (MLP): ~0.99133

Observações: GaussianNB teve desempenho ruim para essa representação; modelos com escala (MLP, SVM, Logistic, KNN) beneficiam‑se de `StandardScaler`.

**Arquivos relevantes**
- `ml_modelo1.ipynb`: notebook orquestrador do experimento (configuração, execução, visualizações).
- `mnist_binary_experiment.py`: funções utilitárias e pipelines (carregamento, avaliação, tuning, salvar/carregar modelos, preprocessing de canvas).
- `streamlit_app.py`: app Streamlit com `st_canvas` para desenhar e classificar como `5` / `not 5`.
- `artifacts/best_mnist_5_model.joblib`: pipeline treinado exportado.
- `requirements.txt`: dependências do projeto.

**Como rodar a app Streamlit localmente**
1. Ative o ambiente virtual do projeto:
```bash
source venv/bin/activate
```
2. Instale dependências (se ainda não instaladas):
```bash
pip install -r requirements.txt
```
3. Rode a app:
```bash
streamlit run streamlit_app.py
```

**Próximos passos sugeridos**
- Gerar versão PDF do relatório (via `pandoc` ou export do Markdown).
- Rodar o experimento com amostra maior (mais dados) para confirmar estabilidade dos rankings.
- Melhorias no Streamlit: interface de confiança (threshold), histórico de previsões e botão para limpar canvas.

Se quiser, eu converto este Markdown para PDF e adiciono figuras/tabelas extraídas do notebook (`ranking`, `matriz de confusão`, `curva ROC`).
