# -*- coding: utf-8 -*-

"""
Disciplina de Inteligência Artificial - Professor Munif - Unicesumar 2026
Versão Melhorada do Trabalho Final
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import VotingClassifier

from sklearn.metrics import (
accuracy_score,
confusion_matrix,
classification_report,
roc_auc_score
)

from imblearn.over_sampling import SMOTE

print("\n--- INICIANDO PREPARAÇÃO DOS DADOS ---")

# =========================================================

# 1. CARREGAMENTO DO DATASET

# =========================================================

try:
    df = pd.read_csv('vgsales.csv')
    print("Dataset carregado com sucesso!")
except FileNotFoundError:
    print("Erro: arquivo 'vgsales.csv' não encontrado.")
    exit()

# =========================================================

# 2. SELEÇÃO DE COLUNAS

# =========================================================

df = df[['Platform', 'Genre', 'Year', 'Publisher', 'Global_Sales']]

# Remove valores nulos

df = df.dropna()

# =========================================================

# 3. CRIAÇÃO DA VARIÁVEL ALVO

# =========================================================

# Jogos com vendas >= 1 milhão serão considerados sucesso

limite = 1.0

df['Categoria_Vendas'] = np.where(
df['Global_Sales'] >= limite,
1,
0
)

# =========================================================

# 4. REMOÇÃO DE COLUNAS QUE CAUSAM DATA LEAKAGE

# =========================================================

# Não usamos Global_Sales como entrada,

# pois ela define a variável alvo.

X = df.drop(['Global_Sales', 'Categoria_Vendas'], axis=1)
y = df['Categoria_Vendas']

# =========================================================

# 5. ONE HOT ENCODING

# =========================================================

X = pd.get_dummies(X)

# =========================================================

# 6. DIVISÃO TREINO / TESTE

# =========================================================

# stratify=y mantém proporção das classes

X_treino, X_teste, y_treino, y_teste = train_test_split(
X,
y,
test_size=0.30,
random_state=42,
stratify=y
)

print(f"Treino: {X_treino.shape[0]} amostras")
print(f"Teste: {X_teste.shape[0]} amostras")

# =========================================================

# 7. BALANCEAMENTO COM SMOTE

# =========================================================

print("\n--- APLICANDO SMOTE ---")

smote = SMOTE(random_state=42)

X_treino_balanceado, y_treino_balanceado = smote.fit_resample(
X_treino,
y_treino
)

print("Balanceamento realizado com sucesso!")

print("\nDistribuição após SMOTE:")
print(y_treino_balanceado.value_counts())

# =========================================================

# 8. NORMALIZAÇÃO PARA O KNN

# =========================================================

scaler = StandardScaler()

X_treino_balanceado = scaler.fit_transform(X_treino_balanceado)
X_teste_normalizado = scaler.transform(X_teste)

# =========================================================

# 9. MODELOS INDIVIDUAIS

# =========================================================

print("\n--- TREINANDO MODELOS ---")

knn = KNeighborsClassifier(
n_neighbors=7,
weights='distance'
)

arvore = DecisionTreeClassifier(
max_depth=10,
min_samples_split=10,
class_weight='balanced',
random_state=42
)

# =========================================================

# 10. ENSEMBLE (SOFT VOTING)

# =========================================================

comite = VotingClassifier(
estimators=[
('KNN', knn),
('Arvore', arvore)
],
voting='soft'
)

# =========================================================

# 11. TREINAMENTO

# =========================================================

comite.fit(
X_treino_balanceado,
y_treino_balanceado
)

print("Comitê treinado com sucesso!")

# =========================================================

# 12. PREVISÕES

# =========================================================

previsoes = comite.predict(X_teste_normalizado)

probabilidades = comite.predict_proba(
X_teste_normalizado
)[:, 1]

# =========================================================

# 13. MÉTRICAS

# =========================================================

print("\n--- RESULTADOS ---")

acuracia = accuracy_score(y_teste, previsoes)

roc_auc = roc_auc_score(
y_teste,
probabilidades
)

print(f"\nAcurácia: {acuracia * 100:.2f}%")
print(f"ROC-AUC: {roc_auc:.4f}")

print("\nRelatório de Classificação:\n")

print(
classification_report(
y_teste,
previsoes,
target_names=['Comum', 'Sucesso']
)
)

# =========================================================

# 14. MATRIZ DE CONFUSÃO

# =========================================================

matriz = confusion_matrix(
y_teste,
previsoes
)

plt.figure(figsize=(7, 6))

sns.heatmap(
matriz,
annot=True,
fmt='d',
cmap='Purples',
xticklabels=[
'Previu Comum',
'Previu Sucesso'
],
yticklabels=[
'Real Comum',
'Real Sucesso'
]
)

plt.title(
'Matriz de Confusão - Ensemble Inteligente'
)

plt.ylabel('Classe Real')
plt.xlabel('Classe Prevista')

plt.tight_layout()

plt.savefig(
'matriz_confusao.png',
dpi=300
)

print("\nImagem salva com sucesso!")

print("\n--- PROCESSO FINALIZADO ---")
