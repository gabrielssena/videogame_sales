Disciplina de Inteligência Artificial - Professor Munif - Unicesumar 2026

# Trabalho Final - Inteligência Artificial: Previsão de Sucesso Comercial de Videogames

## 4.1 Identificação da equipe
### Integrantes
- ANDREY EDUARDO INDRAS - RA: 23050861-2
- GABRIEL DE SOUZA SENA - RA: 23018106-2
- KAUE EMANOEL TOSTA DO AMARAL - RA: 23079542-2

## 4.2 Resumo do projeto

### Contextualização do Tema
A indústria de videogames movimenta bilhões anualmente. O desenvolvimento e o marketing de um novo jogo exigem investimentos massivos e de alto risco. Compreender previamente quais fatores impulsionam o sucesso comercial de um título é um diferencial estratégico para publicadoras e estúdios mitigarem prejuízos.

### Problema Investigado
Como prever se um jogo se tornará um grande sucesso comercial (atingindo ou superando a marca de 1 milhão de cópias vendidas globalmente) utilizando apenas dados de pré-lançamento, como Plataforma, Gênero, Ano de Lançamento e Empresa Publicadora?

### Hipótese da Equipe
Acreditamos que o histórico da indústria possui padrões consistentes atrelados às combinações de gênero, plataforma e publicadora. Nossa hipótese é que um modelo de Inteligência Artificial do tipo *Ensemble*, treinado sobre dados rigorosamente balanceados e normalizados, será capaz de identificar esses padrões e prever a probabilidade de sucesso de um título, superando o desempenho de algoritmos individuais.

### Descrição do Dataset
* **Nome:** Video Game Sales (Kaggle).
* **Amostras:** Aproximadamente 16.598 registros de jogos.
* **Atributos Utilizados (X):** `Platform`, `Genre`, `Year`, `Publisher`.
* **Variável Alvo (y):** `Categoria_Vendas` (1 para "Sucesso" [>= 1 milhão de vendas globais] e 0 para "Comum/Fracasso").
* **Tratamento:**
  - Remoção de valores nulos e da coluna `Global_Sales` (para evitar *data leakage*).
  - Transformação de variáveis categóricas via *One-Hot Encoding*.
  - Divisão Estratificada (70% Treino / 30% Teste).
  - Balanceamento da base de treino utilizando **SMOTE** (Synthetic Minority Over-sampling Technique) para evitar viés para a classe majoritária.
  - Normalização dos dados com **StandardScaler** para otimizar modelos baseados em distância.

### Métodos de IA Utilizados
* **Parte 1 (Modelos Individuais):**
  - **K-Nearest Neighbors (KNN):** Configurado com $k=7$ e pesos baseados em distância (`weights='distance'`).
  - **Árvore de Decisão:** Configurada com controle de profundidade (`max_depth=10`) e pesos balanceados para evitar *overfitting*.
* **Parte 2 (Modelo Múltiplo):**
  - **Voting Classifier (*Ensemble*):** Utiliza a abordagem de *Soft Voting*. Diferente do voto simples, o modelo calcula a média das probabilidades previstas pelo KNN e pela Árvore de Decisão, entregando uma previsão final mais calibrada e inteligente.

### Avaliação dos Modelos
A avaliação foi realizada na base de teste (30% dos dados, isolados do processo de balanceamento SMOTE). As métricas analisadas incluem:
* **Acurácia Geral e Relatório de Classificação (Precision, Recall, F1-Score).**
* **Métrica ROC-AUC:** Para medir a capacidade do *Soft Voting* em distinguir entre as classes independentemente do ponto de corte.
* **Matriz de Confusão:** Para visualizar a proporção de Falsos Positivos e Falsos Negativos.

![Matriz de Confusão](matriz_confusao.png)
*(A imagem acima é gerada dinamicamente pelo script do projeto `codigo_projeto.py` e ilustra o mapeamento de acertos e erros da IA).*

### Comparação dos Resultados
A aplicação do Ensemble via *Soft Voting*, combinada com o SMOTE, apresentou uma evolução clara em relação ao uso de um modelo simples. Enquanto um modelo tradicional tenderia a prever "Comum" para quase todos os jogos (devido ao desbalanceamento original do mercado), a Árvore de Decisão com restrição de profundidade lidou bem com as regras categóricas (como *Publisher*), e o KNN normalizado capturou bem a similaridade entre lançamentos próximos. O *Voting Classifier* uniu a robustez estatística da Árvore com a análise de vizinhança do KNN, resultando em uma métrica ROC-AUC muito mais sólida.

### Conclusão e Análise Crítica
O pipeline desenvolvido provou a hipótese de que técnicas avançadas de pré-processamento (SMOTE e Normalização) aliadas a Modelos Múltiplos geram predições mais confiáveis. Para o contexto de negócios da indústria de games, onde o orçamento é rígido, a redução de **Falsos Positivos** (prever sucesso para um jogo que fracassa) é fundamental para evitar a alocação irresponsável de verbas de marketing. O modelo configurado com *Soft Voting* permite que a diretoria do estúdio analise a probabilidade exata de sucesso antes de aprovar orçamentos milionários, tornando-se uma ferramenta de suporte à decisão altamente valiosa.
