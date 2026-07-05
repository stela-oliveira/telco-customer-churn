# -*- coding: utf-8 -*-
"""
Agrupamento_Churn.py
Segue exatamente o padrão de agrupamento.py do professor (bloco "cartão de crédito
com mais atributos": StandardScaler + elbow method (WCSS) + KMeans final).
"""

import pandas as pd
import plotly.express as px
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

base_churn = pd.read_csv('telco_churn.csv')

# TotalCharges tem strings vazias  converte
base_churn['TotalCharges'] = pd.to_numeric(base_churn['TotalCharges'], errors='coerce')
base_churn.fillna({'TotalCharges': base_churn['TotalCharges'].mean()}, inplace=True)

# =========================================================
# Atributos usados no agrupamento: tenure, MonthlyCharges, TotalCharges
# (mesma lógica do professor: pega colunas numéricas relevantes do negócio)
# =========================================================
X_churn_cluster = base_churn[['tenure', 'MonthlyCharges', 'TotalCharges']].values
X_churn_cluster

scaler_churn_cluster = StandardScaler()
X_churn_cluster = scaler_churn_cluster.fit_transform(X_churn_cluster)

X_churn_cluster

# =========================================================
# Elbow method (WCSS) - igual ao professor, para descobrir o k ideal
# =========================================================
wcss = []
for i in range(1, 11):
    kmeans_churn = KMeans(n_clusters=i, random_state=0, n_init=10)
    kmeans_churn.fit(X_churn_cluster)
    wcss.append(kmeans_churn.inertia_)

wcss

grafico = px.line(x=range(1, 11), y=wcss, title='Elbow Method - Churn')
grafico.write_html('elbow_method_churn.html')   # abre no navegador, interativo

plt.figure()
plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method - Churn')
plt.xlabel('Número de clusters (k)')
plt.ylabel('WCSS')
plt.savefig('elbow_method_churn.png')
plt.close()

# =========================================================
# K-means final (ajuste o n_clusters após olhar o gráfico do elbow;
# 4 é um ponto de partida comum, igual ao exemplo do professor)
# =========================================================
kmeans_churn = KMeans(n_clusters=4, random_state=0, n_init=10)
rotulos = kmeans_churn.fit_predict(X_churn_cluster)

base_churn['cluster'] = rotulos
base_churn.to_csv('Base_cluster_churn.csv', sep=',', index=False)

grafico = px.scatter(x=X_churn_cluster[:, 0], y=X_churn_cluster[:, 1], color=rotulos,
                      labels={'x': 'tenure (padronizado)', 'y': 'MonthlyCharges (padronizado)'},
                      title='Clusters de clientes - tenure x MonthlyCharges')
grafico.write_html('clusters_churn_scatter.html')   # abre no navegador, interativo

plt.figure()
scatter = plt.scatter(X_churn_cluster[:, 0], X_churn_cluster[:, 1], c=rotulos, cmap='viridis')
plt.title('Clusters de clientes - tenure x MonthlyCharges')
plt.xlabel('tenure (padronizado)')
plt.ylabel('MonthlyCharges (padronizado)')
plt.colorbar(scatter, label='cluster')
plt.savefig('clusters_churn_scatter.png')
plt.close()

# =========================================================
# Interpretação: média das variáveis originais por cluster
# (passo que o professor pede explicitamente: "descrever como os grupos se diferenciam")
# =========================================================
perfil_clusters = base_churn.groupby('cluster')[['tenure', 'MonthlyCharges', 'TotalCharges']].mean()
perfil_clusters['qtd_clientes'] = base_churn.groupby('cluster').size()
perfil_clusters['taxa_churn'] = base_churn.groupby('cluster')['Churn'].apply(lambda x: (x == 'Yes').mean())

print(perfil_clusters)
perfil_clusters.to_csv('perfil_clusters_churn.csv')

print('Agrupamento concluído. Arquivos gerados: Base_cluster_churn.csv, perfil_clusters_churn.csv')
