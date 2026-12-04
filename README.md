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

## 4. Base de dados e fonte

Base pública **Pokémon — Weedle's Cave** (Kaggle):
<https://www.kaggle.com/datasets/terminus7/pokemon-challenge>

| Arquivo | Conteúdo | Tamanho |
|---|---|---|
| `dados/pokemon.csv` | Características de cada Pokémon | 800 linhas × 12 colunas |
| `dados/combats.csv` | Histórico de batalhas (`First_pokemon`, `Second_pokemon`, `Winner`) | 50.000 linhas × 3 colunas |

O arquivo `tests.csv` da base (confrontos sem resultado) **não foi utilizado**, pois fizemos a
nossa própria divisão entre treino e teste com os confrontos que têm resultado conhecido.

> **Importante:** os resultados da base foram gerados por um simulador simplificado, que não
> considera todas as regras dos jogos oficiais (tipos, golpes, níveis, habilidades). O sistema
> prevê resultados **de acordo com os padrões dessa base**, e não simula fielmente batalhas oficiais.

## 5. Variáveis utilizadas

São usados os seis atributos numéricos de cada Pokémon:

| Atributo | Descrição |
|---|---|
| HP | Pontos de vida |
| Attack | Ataque físico |
| Defense | Defesa física |
| Sp. Atk | Ataque especial |
| Sp. Def | Defesa especial |
| Speed | Velocidade |

Para cada batalha: 6 atributos do 1º Pokémon (`P1_...`) + 6 do 2º Pokémon (`P2_...`) =
**12 variáveis de entrada**.

- **Variável-alvo:** `1` = vitória do primeiro Pokémon; `0` = vitória do segundo.
- Os **IDs** servem só para ligar `pokemon.csv` a `combats.csv`.
- Os **nomes** servem só para a interface localizar os Pokémon.
- A coluna **Winner** serve só para criar o alvo — não entra como variável de entrada.
- A ordem importa: segundo a descrição da base, o primeiro Pokémon ataca primeiro.

## 6. Análise exploratória

Resultados obtidos ao executar `python preparar_dados.py`:

- `pokemon.csv`: 800 registros; colunas numéricas do tipo inteiro; `Legendary` booleana.
- **Valores ausentes:** 1 Pokémon sem nome (ID 63) e 386 sem `Type 2` (normal: Pokémon com um só tipo).
- `combats.csv`: 50.000 registros, sem valores ausentes.
- **Linhas totalmente repetidas:** 1.952.
- **Duplas diferentes:** 46.226; 3.774 confrontos repetem uma dupla que já apareceu
  (na mesma ordem ou invertida).
- 16 Pokémon não aparecem em nenhum confronto.
- **Distribuição do alvo:** 23.601 vitórias do 1º Pokémon (47,20%) e 26.399 vitórias do 2º (52,80%) —
  classes razoavelmente equilibradas.

## 7. Pré-processamento

1. Verificação de registros inválidos: IDs inexistentes, vencedor diferente dos dois participantes e
   Pokémon lutando contra si mesmo. **Nenhum foi encontrado; nenhum registro foi removido.**
2. **Linhas repetidas foram mantidas**, porque são batalhas válidas registradas pelo simulador.
3. **Prevenção de vazamento:** todas as batalhas de uma mesma dupla (em qualquer ordem) ficam
   no mesmo conjunto (treino *ou* teste). Assim o modelo não é testado em uma batalha que já viu.
4. Junção dos atributos dos dois Pokémon a cada confronto por meio dos IDs.
5. O Pokémon sem nome (ID 63) é usado no treino (o nome não é variável), mas **não aparece na
   interface**, pois não há como identificá-lo para o usuário.

## 8. Árvore de Decisão

A Árvore de Decisão é um algoritmo de aprendizado supervisionado que realiza classificações por meio
de regras organizadas em uma estrutura semelhante a uma árvore. O algoritmo analisa os atributos dos
Pokémon e estabelece divisões que ajudam a determinar a classe prevista.

- **Nó raiz:** início da decisão (a pergunta mais importante).
- **Nós internos:** condições sobre os atributos (ex.: o nó raiz da árvore treinada pergunta se `P1_Speed <= 66,5`).
- **Ramos:** caminhos possíveis (sim / não).
- **Folhas:** classificação final (1º vence ou 2º vence).

**Escolha da profundidade** (`DecisionTreeClassifier`, validação cruzada de 5 dobras feita
**somente no conjunto de treino**, também separando por dupla):

| max_depth | Acurácia na validação | Acurácia no treino |
|---|---|---|
| 3 | 86,15% | 86,15% |
| 5 | 91,29% | 91,54% |
| **7** | **93,50%** | 94,42% |
| Sem limite | 91,20% | 100,00% |

A profundidade **7** foi escolhida. Com profundidade 3 e 5 a árvore é simples demais
(*underfitting*). Sem limite, ela chega a 30 níveis e acerta 100% do treino, mas cai na
validação — sinal claro de **overfitting** (decorou os dados de treino).

A árvore treinada dá quase toda a importância à velocidade: `P1_Speed` (49,4%) e `P2_Speed` (46,5%).

## 9. Naive Bayes Gaussiano

Naive Bayes é um algoritmo de classificação probabilístico baseado no **Teorema de Bayes**:

P(classe | atributos) ∝ P(classe) × P(x₁ | classe) × P(x₂ | classe) × … × P(x₁₂ | classe)

- No treino, o modelo calcula a proporção de cada classe e, para cada atributo dentro de cada
  classe, a **média** e a **variância**.
- A variante **GaussianNB** supõe que cada atributo segue uma **distribuição normal** dentro da
  classe — adequada para atributos numéricos contínuos.
- Na previsão, calcula a probabilidade das duas classes e escolhe a maior.
- **Limitação:** supõe **independência condicional** entre as variáveis. Isso não é verdade
  aqui (os atributos de um mesmo Pokémon tendem a crescer juntos, e o resultado depende da
  *comparação* entre os dois Pokémon), o que ajuda a explicar o desempenho mais baixo.

## 10. ⭐ Regressão Logística — algoritmo adicional

### O que é
A Regressão Logística é um algoritmo de aprendizado supervisionado utilizado para problemas de
**classificação**. Apesar do nome, aqui ela não prevê um valor contínuo, e sim a **probabilidade**
de um registro pertencer a uma classe.

### Como funciona
O algoritmo combina os atributos de entrada usando pesos aprendidos no treinamento:

$$z = b + w_1x_1 + w_2x_2 + \cdots + w_nx_n$$

Depois, transforma `z` em uma probabilidade com a **função sigmoide**:

$$P(y=1 \mid X) = \frac{1}{1 + e^{-z}}$$

- As entradas `x₁ … x₁₂` são os atributos dos dois Pokémon.
- O treinamento ajusta os pesos `w` e o termo `b` para acertar o maior número de batalhas.
- A sigmoide converte qualquer valor de `z` em um número entre 0 e 1.
- **Limite de decisão:** se P ≥ 0,5, a previsão é "1º Pokémon vence"; caso contrário, "2º vence".

### Aplicação no projeto
- Implementada com `Pipeline([StandardScaler(), LogisticRegression(max_iter=1000)])`.
- O **StandardScaler** coloca os atributos na mesma escala (média 0, desvio 1). Por estar dentro
  do Pipeline, ele aprende média e desvio **apenas com os dados de treino**, evitando vazamento.
- Para cada batalha, o modelo informa a probabilidade de vitória do 1º e do 2º Pokémon.
- Os pesos aprendidos confirmam a interpretação: os maiores são os da velocidade
  (`P1_Speed` = +1,91 e `P2_Speed` = −1,85). Velocidade alta do 1º aumenta a chance dele; velocidade
  alta do 2º diminui. O ataque físico vem em seguida (+0,29 e −0,32).

### Resultados e limitações
Avaliada com exatamente as mesmas métricas dos outros dois modelos (seção 12): ficou em
**segundo lugar** em todas elas, acima do Naive Bayes e abaixo da Árvore de Decisão.
Sua limitação é que ela cria uma **fronteira linear** (uma soma ponderada); não consegue
representar regras com limites bem definidos ("se a velocidade do 1º for maior que a do 2º…")
tão bem quanto a árvore.

## 11. Metodologia de treinamento

- Divisão **80% treino (40.000)** / **20% teste (10.000)** com `StratifiedGroupKFold`
  (`random_state=42`): mantém a proporção das classes (47,20% nos dois conjuntos) e
  **nenhuma dupla aparece nos dois conjuntos** (verificado: 0 duplas em comum).
- Os três modelos usam exatamente a mesma divisão.
- A profundidade da árvore foi escolhida com validação cruzada só no treino; o conjunto de teste
  foi usado **apenas uma vez**, na avaliação final.
- Os modelos são salvos em `modelos/` com `joblib`; a interface apenas os carrega (não treina de novo).

## 12. Métricas de avaliação

Classe positiva = **1 (vitória do 1º Pokémon)**. Calculadas no conjunto de teste (10.000 batalhas):

| Algoritmo | Acurácia | Precisão | Recall | F1-Score | AUC-ROC |
|---|---|---|---|---|---|
| Árvore de Decisão | **94,00%** | **93,02%** | **94,36%** | **93,69%** | **96,26%** |
| Naive Bayes | 79,51% | 78,69% | 77,61% | 78,14% | 87,09% |
| Regressão Logística | 88,72% | 88,74% | 87,16% | 87,94% | 92,53% |

- **Acurácia:** proporção de previsões corretas sobre o total.
- **Precisão:** das vezes em que o modelo disse "1º vence", quantas estavam certas.
- **Recall:** das vitórias reais do 1º, quantas o modelo encontrou.
- **F1-Score:** média harmônica de precisão e recall.
- **AUC-ROC:** capacidade de separar as duas classes em todos os limiares (usa as probabilidades).

**Relatório por classe:**

| Algoritmo | Classe | Precisão | Recall | F1 | Suporte |
|---|---|---|---|---|---|
| Árvore de Decisão | 2º vence | 94,90% | 93,67% | 94,28% | 5.280 |
| Árvore de Decisão | 1º vence | 93,02% | 94,36% | 93,69% | 4.720 |
| Naive Bayes | 2º vence | 80,22% | 81,21% | 80,72% | 5.280 |
| Naive Bayes | 1º vence | 78,69% | 77,61% | 78,14% | 4.720 |
| Regressão Logística | 2º vence | 88,70% | 90,11% | 89,40% | 5.280 |
| Regressão Logística | 1º vence | 88,74% | 87,16% | 87,94% | 4.720 |

## 13. Matrizes de confusão

Linhas = classe real; colunas = classe prevista.

| Algoritmo | VN (2º certo) | FP | FN | VP (1º certo) | Total de erros |
|---|---|---|---|---|---|
| Árvore de Decisão | 4.946 | 334 | 266 | 4.454 | 600 |
| Naive Bayes | 4.288 | 992 | 1.057 | 3.663 | 2.049 |
| Regressão Logística | 4.758 | 522 | 606 | 4.114 | 1.128 |

![Matrizes de confusão](resultados/matrizes_confusao.png)

## 14. Gráficos comparativos

![Comparação das métricas](resultados/comparacao_metricas.png)

![Curva ROC](resultados/curva_roc.png)

## 15. Interpretação dos resultados

- Nesta divisão de dados, a **Árvore de Decisão** obteve o maior valor nas cinco métricas
  (acurácia 94,00%, AUC-ROC 96,26%). A **Regressão Logística** ficou em segundo e o
  **Naive Bayes** em terceiro em todas elas.
- **Matrizes:** a árvore erra 600 de 10.000 batalhas; a Regressão Logística, 1.128; o Naive Bayes,
  2.049 — mais que o triplo da árvore. Nos três modelos os erros se dividem de forma parecida entre
  falsos positivos e falsos negativos, ou seja, nenhum deles favorece muito uma das classes.
- **Por que a árvore foi melhor?** A velocidade concentra cerca de 96% da importância da árvore.
  O resultado depende principalmente de *qual dos dois é mais rápido*, e a árvore representa
  bem esse tipo de regra de comparação com limites.
- A **Regressão Logística** capta a mesma tendência (os maiores pesos são os de velocidade), mas
  por ser linear perde parte dos casos próximos do limite.
- O **Naive Bayes** sofre com a hipótese de independência entre os atributos.
- Resposta à pergunta central: **sim**, os três algoritmos previram o vencedor muito acima do
  acaso (AUC de 87% a 96%; a linha diagonal da curva ROC equivale a 50%), com diferenças
  claras entre eles.

## 16. Limitações

- A base vem de um simulador simplificado, não das regras completas dos jogos.
- Usamos só os seis atributos numéricos; tipo, geração e lendário ficaram de fora.
- Os números valem para esta divisão (`random_state=42`); outra divisão pode mudar levemente os valores.
- O Pokémon de ID 63 (sem nome no CSV) não pode ser escolhido na interface.
- As imagens da interface vêm da internet (projeto público PokeAPI); sem conexão, as imagens não
  aparecem, mas o restante funciona. Formas Mega/alternativas mostram a imagem da forma base.

## 17. Tecnologias utilizadas

Python · Pandas · NumPy · Scikit-learn · Matplotlib · Seaborn · Streamlit · Joblib · Git/GitHub

## 18. Instalação e execução (Windows)

Pré-requisito: [Python 3.10 ou superior](https://www.python.org/downloads/) (marque
**"Add Python to PATH"** na instalação).

Abra a pasta do projeto no VS Code e, no terminal (`Ctrl + '`), execute:

```bat
:: 1. Criar e ativar o ambiente virtual
python -m venv venv
venv\Scripts\activate

:: 2. Instalar as dependências
pip install -r requirements.txt

:: 3. (Opcional) Ver a análise exploratória
python preparar_dados.py

:: 4. Treinar os três modelos (gera a pasta modelos/)
python treinamento.py

:: 5. Calcular as métricas e gerar os gráficos (pasta resultados/)
python avaliacao.py

:: 6. Abrir a interface no navegador
streamlit run app.py
```

Os modelos e resultados já vêm prontos no projeto, então é possível ir direto ao passo 6.
Se o PowerShell bloquear a ativação do ambiente, use
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` ou abra o terminal no modo **Prompt de Comando**.

### Estrutura de arquivos

```
batalha-pokemon/
├── dados/                  pokemon.csv, combats.csv
├── modelos/                3 modelos treinados + conjunto de teste
├── resultados/             métricas (CSV) e gráficos (PNG)
├── .streamlit/config.toml  tema claro da interface
├── preparar_dados.py       leitura, análise, limpeza e preparação
├── treinamento.py          divisão, escolha da profundidade e treino
├── avaliacao.py            métricas, tabelas e gráficos
├── app.py                  interface web (Streamlit)
├── requirements.txt
├── .gitignore
└── README.md
```
