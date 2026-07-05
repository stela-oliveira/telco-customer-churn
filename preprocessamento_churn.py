# -*- coding: utf-8 -*-
"""
Pré-Processamento_Churn.py
Segue exatamente o padrão de preprocessamento_credit_data.py / preprocessamento_census.py
do professor.
"""

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# =========================================================
# Exploração dos dados
# =========================================================
# https://www.kaggle.com/datasets/blastchar/telco-customer-churn
base_churn = pd.read_csv('telco_churn.csv')

base_churn.shape
base_churn.head()
base_churn.describe()

# TotalCharges veio como texto (tem espaços em branco em clientes com tenure=0)
base_churn.dtypes

# =========================================================
# Tratamento de valores inconsistentes / faltantes
# =========================================================
# TotalCharges tem strings vazias -> converte para número e vira NaN
base_churn['TotalCharges'] = pd.to_numeric(base_churn['TotalCharges'], errors='coerce')

base_churn.isnull().sum()

# Preenche os NaN de TotalCharges com a média (mesmo padrão do professor)
base_churn.fillna({'TotalCharges': base_churn['TotalCharges'].mean()}, inplace=True)

base_churn.isnull().sum()

# Remove a coluna customerID (não é atributo previsor, é apenas identificador)
base_churn.drop('customerID', axis=1, inplace=True)

# =========================================================
# Visualização dos dados
# =========================================================
np.unique(base_churn['Churn'], return_counts=True)

sns.countplot(x=base_churn['Churn'])
plt.savefig('grafico_churn_contagem.png')
plt.close()

plt.hist(x=base_churn['tenure'])
plt.savefig('grafico_tenure_hist.png')
plt.close()

plt.hist(x=base_churn['MonthlyCharges'])
plt.savefig('grafico_monthlycharges_hist.png')
plt.close()

# =========================================================
# Divisão entre previsores e classe
# =========================================================
base_churn.columns

# Após remover customerID, sobram 22 colunas (índices 0 a 21).
# A última (21) é Churn; todas as outras (0 a 20) são previsoras.
X_churn = base_churn.iloc[:, 0:21].values   # todas as colunas menos Churn
X_churn

y_churn = base_churn.iloc[:, 21].values     # coluna Churn
y_churn

# =========================================================
# Tratamento de atributos categóricos - LabelEncoder
# =========================================================
from sklearn.preprocessing import LabelEncoder

# Colunas categóricas (índices dentro de X_churn, sem contar Churn):
# 0 gender, 2 Partner, 3 Dependents, 5 PhoneService, 6 MultipleLines,
# 7 InternetService, 8 OnlineSecurity, 9 OnlineBackup, 10 DeviceProtection,
# 11 TechSupport, 12 StreamingTV, 13 StreamingMovies, 14 Contract,
# 15 PaperlessBilling, 16 PaymentMethod

label_encoder_gender = LabelEncoder()
label_encoder_partner = LabelEncoder()
label_encoder_dependents = LabelEncoder()
label_encoder_phoneservice = LabelEncoder()
label_encoder_multiplelines = LabelEncoder()
label_encoder_internetservice = LabelEncoder()
label_encoder_onlinesecurity = LabelEncoder()
label_encoder_onlinebackup = LabelEncoder()
label_encoder_deviceprotection = LabelEncoder()
label_encoder_techsupport = LabelEncoder()
label_encoder_streamingtv = LabelEncoder()
label_encoder_streamingmovies = LabelEncoder()
label_encoder_contract = LabelEncoder()
label_encoder_paperlessbilling = LabelEncoder()
label_encoder_paymentmethod = LabelEncoder()

X_churn[:, 0] = label_encoder_gender.fit_transform(X_churn[:, 0])
X_churn[:, 2] = label_encoder_partner.fit_transform(X_churn[:, 2])
X_churn[:, 3] = label_encoder_dependents.fit_transform(X_churn[:, 3])
X_churn[:, 5] = label_encoder_phoneservice.fit_transform(X_churn[:, 5])
X_churn[:, 6] = label_encoder_multiplelines.fit_transform(X_churn[:, 6])
X_churn[:, 7] = label_encoder_internetservice.fit_transform(X_churn[:, 7])
X_churn[:, 8] = label_encoder_onlinesecurity.fit_transform(X_churn[:, 8])
X_churn[:, 9] = label_encoder_onlinebackup.fit_transform(X_churn[:, 9])
X_churn[:, 10] = label_encoder_deviceprotection.fit_transform(X_churn[:, 10])
X_churn[:, 11] = label_encoder_techsupport.fit_transform(X_churn[:, 11])
X_churn[:, 12] = label_encoder_streamingtv.fit_transform(X_churn[:, 12])
X_churn[:, 13] = label_encoder_streamingmovies.fit_transform(X_churn[:, 13])
X_churn[:, 14] = label_encoder_contract.fit_transform(X_churn[:, 14])
X_churn[:, 15] = label_encoder_paperlessbilling.fit_transform(X_churn[:, 15])
X_churn[:, 16] = label_encoder_paymentmethod.fit_transform(X_churn[:, 16])

X_churn[0]

# y também precisa virar número (No=0, Yes=1) para classification_report/accuracy funcionarem bem
label_encoder_churn = LabelEncoder()
y_churn = label_encoder_churn.fit_transform(y_churn)
y_churn

# =========================================================
# Escalonamento dos valores (StandardScaler, igual ao professor)
# =========================================================
from sklearn.preprocessing import StandardScaler
scaler_churn = StandardScaler()
X_churn = scaler_churn.fit_transform(X_churn)

X_churn[0]

# =========================================================
# Divisão das bases em treinamento e teste
# =========================================================
from sklearn.model_selection import train_test_split

X_churn_treinamento, X_churn_teste, y_churn_treinamento, y_churn_teste = train_test_split(
    X_churn, y_churn, test_size=0.15, random_state=0)

X_churn_treinamento.shape, y_churn_treinamento.shape
X_churn_teste.shape, y_churn_teste.shape

# =========================================================
# Salvar as variáveis (igual ao professor: census.pkl / credit.pkl)
# =========================================================
import pickle

with open('churn.pkl', mode='wb') as f:
    pickle.dump([X_churn_treinamento, y_churn_treinamento, X_churn_teste, y_churn_teste], f)

print('Pré-processamento concluído. Arquivo churn.pkl gerado com sucesso.')
