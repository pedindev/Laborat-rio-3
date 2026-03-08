# Laboratório 3 

## Objetivo 
Implementar o bloco **Decoder** para gerar texto de forma sequencial (uma palavra por vez), garantindo que o modelo não "preveja" o futuro indevidamente.

## 🛠️ O que foi feito

- **Máscara Causal**  
  Criada uma matriz com `-∞` para bloquear o acesso a palavras futuras durante o cálculo (atenção causal).

- **Cross-Attention**  
  Implementada a ponte que conecta o que o Decoder está gerando com a "memória" vinda do Encoder.

- **Loop de Geração**  
  Criado um laço de repetição que gera tokens **um a um** até encontrar o sinal de parada `<EOS>`.

## Como Rodar

1. Instale as bibliotecas necessárias:
   ```bash
   pip install numpy pandas matplotlib

## Resultado Esperado

O script gera um log detalhado no terminal
Exporta automaticamente o arquivo:
resultado_laboratorio3.pdf