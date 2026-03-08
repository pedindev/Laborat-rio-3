import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#CONFIGURAÇÕES INICIAIS

NUMERO_DE_CAMADAS = 6
D_MODEL = 64  # Tamanho do vetor de cada palavra
D_K = 64      # Tamanho das matrizes de busca na Atenção
D_FF = 256    # Tamanho da expansão na rede neural densa
VOCAB_SIZE = 10 
EPSILON = 1e-6 # Valor minúsculo para evitar erro de divisão por zero

# Dicionário para tradução no PDF
vocab_tradutor = {
    0: "<START>", 1: "o", 2: "banco", 3: "bloqueou", 
    4: "meu", 5: "cartao", 6: "com", 7: "sucesso", 8: "<EOS>", 9: "!"
}

# Simulando o 'Vetor Z' anterior
encoder_out = np.random.randn(1, 5, D_MODEL)

# GERADOR
contexto_ids = [0]
print("Iniciando Geração Autoregressiva")



for passo in range(10):
    
    #PREPARAÇÃO DOS DADOS
    
    tabela_embeddings = np.random.randn(VOCAB_SIZE, D_MODEL)
    X = np.expand_dims(tabela_embeddings[contexto_ids], axis=0)
    seq_len = X.shape[1]

    for i in range(NUMERO_DE_CAMADAS):

        #MODELO MATEMÁTICO (Self-Attention com Máscara)
        
        W_Q1 = np.random.randn(D_MODEL, D_K)
        W_K1 = np.random.randn(D_MODEL, D_K)
        W_V1 = np.random.randn(D_MODEL, D_K)

        Q1, K1, V1 = X @ W_Q1, X @ W_K1, X @ W_V1
        scores1 = (Q1 @ K1.transpose(0, 2, 1)) / np.sqrt(D_K)

        # APLICANDO A MÁSCARA CAUSAL
        mask = np.zeros((seq_len, seq_len))
        mask[np.triu_indices(seq_len, k=1)] = -np.inf
        scores1 += mask

        pesos1 = np.exp(scores1) / np.sum(np.exp(scores1), axis=-1, keepdims=True)
        X_atencao1 = pesos1 @ V1

        #SOMA E NORMALIZAÇÃO 1
        
        X = (X + X_atencao1)
        media_1 = np.mean(X, axis=-1, keepdims=True)
        variancia_1 = np.var(X, axis=-1, keepdims=True)
        X = (X - media_1) / np.sqrt(variancia_1 + EPSILON)

        # CROSS-ATTENTION (Ponte Decoder-Encoder)
        
        W_Q2 = np.random.randn(D_MODEL, D_K)
        W_K2 = np.random.randn(D_MODEL, D_K)
        W_V2 = np.random.randn(D_MODEL, D_K)

        Q2 = X @ W_Q2  
        K2 = encoder_out @ W_K2  
        V2 = encoder_out @ W_V2  

        scores2 = (Q2 @ K2.transpose(0, 2, 1)) / np.sqrt(D_K)
        pesos2 = np.exp(scores2) / np.sum(np.exp(scores2), axis=-1, keepdims=True)
        X_atencao2 = pesos2 @ V2

        #SOMA E NORMALIZAÇÃO 2
        
        X = (X + X_atencao2)
        media_2 = np.mean(X, axis=-1, keepdims=True)
        variancia_2 = np.var(X, axis=-1, keepdims=True)
        X = (X - media_2) / np.sqrt(variancia_2 + EPSILON)

        # FEED-FORWARD
        
        W1, b1 = np.random.randn(D_MODEL, D_FF), np.random.randn(D_FF)
        W2, b2 = np.random.randn(D_FF, D_MODEL), np.random.randn(D_MODEL)

        camada_oculta = np.maximum(0, (X @ W1) + b1)
        X_ffn = camada_oculta @ W2 + b2
        
        # SOMA E NORMALIZAÇÃO 3 
        
        X = (X + X_ffn)
        media_3 = np.mean(X, axis=-1, keepdims=True)
        variancia_3 = np.var(X, axis=-1, keepdims=True)
        X = (X - media_3) / np.sqrt(variancia_3 + EPSILON)

    # PREDIÇÃO DO PRÓXIMO TOKEN

    W_saida = np.random.randn(D_MODEL, VOCAB_SIZE)
    logits = X[:, -1, :] @ W_saida

    proximo_id = np.argmax(logits)
    contexto_ids.append(proximo_id)

    print(f"Passo {passo+1}: Gerou a palavra '{vocab_tradutor.get(proximo_id, proximo_id)}'")

    if proximo_id == 8: # <EOS>
        break

print(f"\nSequência final de IDs: {contexto_ids}")



#GERAÇÃO DO PDF

print("\nGerando PDF de resultados...")

dados_tabela = []
for i, id_gerado in enumerate(contexto_ids):
    dados_tabela.append({
        "Passo": i,
        "Token ID": id_gerado,
        "Palavra": vocab_tradutor.get(id_gerado, "Desconhecido")
    })

df = pd.DataFrame(dados_tabela)

fig, ax = plt.subplots(figsize=(6, 4))
ax.axis('tight')
ax.axis('off')

tabela = ax.table(
    cellText=df.values, 
    colLabels=df.columns, 
    cellLoc='center', 
    loc='center',
    colColours=["#f2f2f2"] * 3
)

tabela.auto_set_font_size(False)
tabela.set_fontsize(10)
tabela.scale(1.2, 1.8)

plt.title("Relatorio de Geracao - Laboratorio 3", pad=20, fontweight='bold')
plt.savefig("resultado_laboratorio3.pdf", bbox_inches='tight')

print("PDF 'resultado_laboratorio3.pdf' criado com sucesso!")