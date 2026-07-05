# -*- coding: utf-8 -*-
"""
Naive_Bayes_Churn.py
Segue exatamente o padrão de naive_bayes.py do professor.
"""

from sklearn.naive_bayes import GaussianNB
import pickle

with open('churn.pkl', 'rb') as f:
    X_churn_treinamento, y_churn_treinamento, X_churn_teste, y_churn_teste = pickle.load(f)

X_churn_treinamento.shape, y_churn_treinamento.shape
X_churn_teste.shape, y_churn_teste.shape

naive_churn = GaussianNB()
naive_churn.fit(X_churn_treinamento, y_churn_treinamento)

previsoes = naive_churn.predict(X_churn_teste)
previsoes

y_churn_teste

from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

accuracy_score(y_churn_teste, previsoes)
confusion_matrix(y_churn_teste, previsoes)

print('Accuracy Naive Bayes:', accuracy_score(y_churn_teste, previsoes))
print('Matriz de confusão:\n', confusion_matrix(y_churn_teste, previsoes))
print(classification_report(y_churn_teste, previsoes))

# OBS: o yellowbrick (usado pelo professor) tem incompatibilidade conhecida
# com versões recentes do scikit-learn. Usamos o ConfusionMatrixDisplay nativo,
# que mostra exatamente a mesma informação.
from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

ConfusionMatrixDisplay.from_estimator(naive_churn, X_churn_teste, y_churn_teste)
plt.title('Matriz de Confusão - Naive Bayes (Churn)')
plt.savefig('confusion_matrix_naive_bayes.png')
plt.close()
