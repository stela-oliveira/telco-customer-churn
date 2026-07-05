import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

base_churn = pd.read_csv('telco_churn.csv')


# Monta "transações" para cada cliente, lista dos serviços/condições
colunas_transacao = [
    'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod', 'Churn'
]

def monta_transacao(linha):
    itens = []
    for coluna in colunas_transacao:
        valor = linha[coluna]
        # Ignora valores irrelevantes tipo "No internet service"/"No phone service"
        if valor not in ['No', 'No internet service', 'No phone service']:
            itens.append(f'{coluna}={valor}')
        elif valor == 'No' and coluna in ['PaperlessBilling', 'Churn']:
            # Para PaperlessBilling e Churn, "No" também é uma informação relevante
            itens.append(f'{coluna}={valor}')
    return itens

transacoes = base_churn.apply(monta_transacao, axis=1)
transacoes

# TransactionEncoder para transformar a lista de transações em um DataFrame binário
transactionEncoder = TransactionEncoder()
transacoes_ary = transactionEncoder.fit(transacoes).transform(transacoes)
df_transacoes = pd.DataFrame(transacoes_ary, columns=transactionEncoder.columns_)
df_transacoes


frequent_itemsets = apriori(df_transacoes, min_support=0.10, use_colnames=True)

# Regras de associação
regras = association_rules(frequent_itemsets, metric='confidence', min_threshold=0.50)

regras = regras[(regras['confidence'] >= 0.5) & (regras['lift'] >= 1.2)]
regras = regras[['antecedents', 'consequents', 'support', 'confidence', 'lift']]
regras = regras.sort_values('lift', ascending=False)
regras

regras.to_csv('regras_associacao_churn.csv', sep=',', index=False)

# Foco especial: regras que têm Churn=Yes como consequente, mais interessante para a interpretação
regras_churn = regras[regras['consequents'].astype(str).str.contains('Churn=Yes')]
regras_churn.to_csv('regras_associacao_apenas_churn.csv', sep=',', index=False)

print(regras_churn.head(10))
print('Apriori concluído. Arquivos gerados: regras_associacao_churn.csv, regras_associacao_apenas_churn.csv')
