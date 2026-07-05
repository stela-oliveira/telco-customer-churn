# -*- coding: utf-8 -*-
"""
kNN_Churn.py
Segue exatamente o padrão de knn.py do professor.
"""

import pickle

with open('churn.pkl', 'rb') as f:
    X_churn_treinamento, y_churn_treinamento, X_churn_teste, y_churn_teste = pickle.load(f)

X_churn_treinamento.shape, y_churn_treinamento.shape
X_churn_teste.shape, y_churn_teste.shape

from sklearn.neighbors import KNeighborsClassifier

knn_churn = KNeighborsClassifier(n_neighbors=5)   # default 3 ou 5, conforme o slide
knn_churn.fit(X_churn_treinamento, y_churn_treinamento)

previsoes = knn_churn.predict(X_churn_teste)
previsoes

y_churn_teste

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

print('Accuracy kNN:', accuracy_score(y_churn_teste, previsoes))
print('Matriz de confusão:\n', confusion_matrix(y_churn_teste, previsoes))
print(classification_report(y_churn_teste, previsoes))

ConfusionMatrixDisplay.from_estimator(knn_churn, X_churn_teste, y_churn_teste)
plt.title('Matriz de Confusão - kNN (Churn)')
plt.savefig('confusion_matrix_knn.png')
plt.close()
