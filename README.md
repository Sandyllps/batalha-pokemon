# ⚡ Batalha Pokémon — Sistema Inteligente de Previsão de Vencedores

Projeto acadêmico da disciplina de **Sistemas Inteligentes**, desenvolvido em Python com
algoritmos de aprendizado de máquina supervisionado.

---

## 1. Apresentação do projeto

O sistema prevê qual de dois Pokémon provavelmente venceria uma batalha. O usuário escolhe
dois Pokémon em uma página web; o programa busca automaticamente os atributos de cada um e
envia esses dados a **três modelos de classificação** já treinados:

1. Árvore de Decisão (obrigatório);
2. Naive Bayes Gaussiano (obrigatório);
3. **Regressão Logística** (algoritmo adicional — ponto extra).

Cada modelo faz a sua própria previsão, e a mesma página mostra o desempenho geral dos
três no conjunto de teste.

## 2. Problema

**Pergunta central:** é possível utilizar diferentes algoritmos de aprendizado de máquina para
prever o resultado de batalhas entre Pokémon utilizando seus atributos individuais?

## 3. Objetivo geral

Treinar, avaliar e comparar três classificadores que preveem o vencedor de um confronto a partir
dos atributos numéricos dos dois Pokémon, e disponibilizar essas previsões em uma interface web.

