# ⚡ Batalha Pokémon — Sistema Inteligente de Previsão de Vencedores

Projeto desenvolvido para a disciplina de **Sistemas Inteligentes**. A aplicação utiliza modelos de aprendizado de máquina para prever qual de dois Pokémon tem maior probabilidade de vencer um confronto, com base nos atributos numéricos dos participantes.

## 1. Apresentação e objetivo

O usuário escolhe dois Pokémon na interface web. O sistema consulta os atributos de cada um e apresenta as previsões de três classificadores:

- Árvore de Decisão;
- Naive Bayes Gaussiano;
- Regressão Logística.

Cada modelo faz sua previsão de forma independente. A aplicação também apresenta os resultados da avaliação dos modelos no conjunto de teste, permitindo comparar o desempenho dos algoritmos.

O objetivo é treinar e comparar os classificadores e disponibilizar suas previsões em uma interface simples.

## 2. Base de dados

Foi utilizada a base pública [Pokémon — Weedle's Cave](https://www.kaggle.com/datasets/terminus7/pokemon-challenge), disponível no Kaggle.

O projeto utiliza dois arquivos:

- `dados/pokemon.csv`: contém os dados e atributos dos Pokémon.
- `dados/combats.csv`: contém os confrontos e o vencedor de cada batalha.

O arquivo `tests.csv`, que contém confrontos sem resultado conhecido, não foi utilizado. A divisão entre treinamento e teste foi feita com os confrontos identificados em `combats.csv`.

**Limitação da base:** os resultados foram produzidos por um simulador simplificado. Eles não representam todas as regras dos jogos oficiais, como tipos, golpes, níveis, habilidades e itens. Portanto, o sistema aprende os padrões presentes nessa base e não reproduz fielmente uma batalha oficial.

## 3. Análise e preparação dos dados

A base original contém 800 registros de Pokémon e 50.000 confrontos. Na análise exploratória foram identificados:

- 1 Pokémon sem nome (ID 63);
- 386 registros sem valor em `Type 2`, situação esperada para Pokémon que possuem apenas um tipo;
- 1.952 linhas totalmente duplicadas em `combats.csv`;
- nenhum valor ausente nas colunas dos confrontos;
- nenhum confronto inválido nas verificações realizadas.

A limpeza removeu as 1.952 linhas totalmente duplicadas. Confrontos da mesma dupla em ordem inversa não foram removidos como duplicatas exatas; em vez disso, foram agrupados na separação entre treinamento e teste para evitar que a mesma dupla aparecesse nos dois conjuntos.

Após a limpeza, a base utilizada ficou com **48.048 confrontos**.

### Variáveis utilizadas

São utilizados seis atributos numéricos de cada Pokémon:

| Atributo | Descrição |
|---|---|
| HP | Pontos de vida |
| Attack | Ataque físico |
| Defense | Defesa física |
| Sp. Atk | Ataque especial |
| Sp. Def | Defesa especial |
| Speed | Velocidade |

Cada confronto gera 12 variáveis de entrada: seis atributos do primeiro Pokémon (`P1_`) e seis do segundo (`P2_`).

A variável-alvo é definida da seguinte forma:

- `1`: vitória do primeiro Pokémon;
- `0`: vitória do segundo Pokémon.

Os IDs são utilizados para relacionar os arquivos CSV. O nome é utilizado na interface. A coluna `Winner` serve somente para criar a variável-alvo e não é utilizada como entrada dos modelos. A ordem dos participantes é mantida porque, na base, o primeiro Pokémon ataca primeiro.

O Pokémon de ID 63 não aparece na seleção da interface por não possuir nome, mas seus atributos numéricos podem ser utilizados na preparação dos confrontos.

## 4. Algoritmos utilizados

Foram utilizados os dois algoritmos clássicos escolhidos para o projeto — Árvore de Decisão e Naive Bayes — e a Regressão Logística como algoritmo adicional.

### Árvore de Decisão

É um algoritmo de classificação que organiza decisões em uma estrutura de árvore. Cada nó representa uma condição sobre um atributo, os ramos representam os caminhos possíveis e as folhas indicam a classe prevista.

No projeto, foram testados os valores de `max_depth` 3, 5, 7 e `None`. A escolha foi feita por validação cruzada apenas nos dados de treinamento. A profundidade 7 apresentou a melhor acurácia média de validação e foi utilizada no modelo final.

| `max_depth` | Acurácia média na validação | Desvio-padrão | Acurácia no treino |
|---:|---:|---:|---:|
| 3 | 85,92% | 0,50 p.p. | 86,10% |
| 5 | 91,20% | 0,44 p.p. | 91,59% |
| 7 | **93,30%** | 0,34 p.p. | 94,26% |
| Sem limite (`None`) | 91,56% | 0,36 p.p. | 99,99% |

A árvore sem limite teve desempenho quase perfeito no treinamento, mas resultado inferior na validação, indicando overfitting. Por isso, foi escolhida a profundidade 7.

### Naive Bayes Gaussiano

Naive Bayes é um classificador probabilístico baseado no Teorema de Bayes. A variante `GaussianNB` é utilizada com atributos numéricos e considera uma distribuição normal para cada atributo dentro de cada classe.

O algoritmo estima as probabilidades das classes e dos atributos a partir dos dados de treinamento. Uma de suas hipóteses é a independência condicional entre os atributos dentro de cada classe. Essa hipótese pode não representar bem a relação entre características de um mesmo Pokémon e pode ter contribuído para o desempenho obtido neste projeto.

### Regressão Logística — algoritmo adicional

A Regressão Logística é um algoritmo de classificação que estima a probabilidade de uma observação pertencer a uma classe. Apesar do nome, neste projeto ela não prevê um valor contínuo: prevê a probabilidade de vitória do primeiro Pokémon.

O modelo combina os atributos de entrada por meio de pesos aprendidos durante o treinamento:

\[
z = b + w_1x_1 + w_2x_2 + \cdots + w_{12}x_{12}
\]

Em seguida, transforma esse valor em uma probabilidade usando a função sigmoide:

\[
P(y=1\mid X) = \frac{1}{1+e^{-z}}
\]

A previsão é de vitória do primeiro Pokémon quando a probabilidade da classe 1 é igual ou superior a 0,5; caso contrário, a previsão é de vitória do segundo.

No código, o modelo é implementado com `StandardScaler` e `LogisticRegression(max_iter=1000)` dentro de um `Pipeline`. Dessa forma, a padronização é ajustada com os dados de treinamento e aplicada aos demais dados sem utilizar informações do conjunto de teste durante o ajuste.

## 5. Metodologia de treinamento

Depois da limpeza, os 48.048 confrontos foram separados em aproximadamente 80% para treinamento e 20% para teste:

| Conjunto | Quantidade |
|---|---:|
| Treinamento | 38.437 |
| Teste | 9.611 |
| Total | 48.048 |

Foi utilizado `StratifiedGroupKFold`, com `random_state=42`, para manter a proporção das classes e agrupar confrontos da mesma dupla, independentemente da ordem. A verificação da divisão resultou em **zero duplas em comum** entre treinamento e teste.

Os três modelos utilizam a mesma divisão. A profundidade da Árvore de Decisão foi escolhida por validação cruzada somente no conjunto de treinamento. O conjunto de teste foi reservado para a avaliação final.

Os modelos treinados e o conjunto de teste são salvos em `modelos/`, no formato Joblib. A interface carrega esses arquivos e não realiza um novo treinamento a cada acesso.

## 6. Avaliação e resultados

As métricas foram calculadas sobre os **9.611 confrontos do conjunto de teste**. Na tabela principal, Precisão, Recall e F1-Score consideram como classe positiva a vitória do primeiro Pokémon (`1`). A Acurácia considera todas as previsões, e a AUC-ROC é calculada a partir das probabilidades previstas.

| Algoritmo | Acurácia | Precisão | Recall | F1-Score | AUC-ROC |
|---|---:|---:|---:|---:|---:|
| Árvore de Decisão | **93,71%** | **91,83%** | **95,13%** | **93,45%** | **96,37%** |
| Naive Bayes | 80,17% | 78,61% | 79,65% | 79,12% | 87,85% |
| Regressão Logística | 89,26% | 88,69% | 88,53% | 88,61% | 92,73% |

A Árvore de Decisão apresentou os maiores valores nas cinco métricas. A Regressão Logística ficou em segundo lugar e o Naive Bayes apresentou os menores resultados nesta divisão dos dados.

### Matrizes de confusão

As matrizes seguem a convenção: linhas representam as classes reais e colunas representam as classes previstas. Na tabela abaixo, VN corresponde aos acertos da classe 0 (vitória do segundo Pokémon), e VP aos acertos da classe 1 (vitória do primeiro Pokémon).

| Algoritmo | VN | FP | FN | VP | Erros |
|---|---:|---:|---:|---:|---:|
| Árvore de Decisão | 4.692 | 384 | 221 | 4.314 | 605 |
| Naive Bayes | 4.093 | 983 | 923 | 3.612 | 1.906 |
| Regressão Logística | 4.564 | 512 | 520 | 4.015 | 1.032 |

### Gráficos gerados

**Comparação das métricas**

![Comparação das métricas dos modelos](resultados/comparacao_metricas.png)

**Matrizes de confusão**

![Matrizes de confusão dos modelos](resultados/matrizes_confusao.png)

**Curva ROC**

![Curva ROC dos modelos](resultados/curva_roc.png)

Os arquivos CSV com as métricas, matrizes e relatórios por classe também ficam disponíveis na pasta `resultados/`.

## 7. Limitações

- A base representa confrontos de um simulador simplificado e não contempla todas as regras dos jogos oficiais.
- Foram utilizados somente seis atributos numéricos de cada Pokémon. Tipo, geração e condição de lendário não foram utilizados como variáveis de entrada.
- Os resultados correspondem à divisão de treinamento e teste utilizada (`random_state=42`). Outra divisão pode produzir métricas diferentes.
- O Pokémon de ID 63 não pode ser selecionado na interface porque não possui nome na base.
- As imagens são carregadas da PokeAPI pela internet. Sem conexão, as imagens podem não aparecer, embora as demais funções da aplicação continuem disponíveis.

## 8. Tecnologias e execução

### Tecnologias

- Python;
- Pandas e NumPy;
- Scikit-learn;
- Matplotlib e Seaborn;
- Streamlit;
- Joblib e PyArrow;
- Git e GitHub.

### Requisitos

- Python **3.11 ou superior**;
- conexão com a internet para carregar as imagens dos Pokémon.

### Instalação e execução no Windows

Abra a pasta do projeto no VS Code e execute os comandos abaixo no PowerShell.

1. Crie o ambiente virtual:

```powershell
python -m venv .venv
```

2. Ative o ambiente virtual:

```powershell
.\.venv\Scripts\Activate.ps1
```

Se o PowerShell bloquear a execução do script de ativação, libere-a somente na sessão atual do terminal e tente novamente:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

3. Instale as dependências:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

4. Para reproduzir a preparação, o treinamento e a avaliação, execute na ordem:

```powershell
python preparar_dados.py
python treinamento.py
python avaliacao.py
```

5. Inicie a aplicação:

```powershell
streamlit run app.py
```

Os modelos e resultados gerados já estão incluídos no projeto. Portanto, para apenas abrir a aplicação, depois de instalar as dependências, basta executar `streamlit run app.py`.

### Estrutura do projeto

```text
batalha-pokemon/
├── dados/
│   ├── pokemon.csv
│   └── combats.csv
├── modelos/
│   ├── arvore_decisao.joblib
│   ├── naive_bayes.joblib
│   ├── regressao_logistica.joblib
│   └── conjunto_teste.joblib
├── resultados/
│   ├── metricas_modelos.csv
│   ├── relatorio_por_classe.csv
│   ├── matrizes_confusao.csv
│   ├── escolha_profundidade.csv
│   ├── comparacao_metricas.png
│   ├── matrizes_confusao.png
│   └── curva_roc.png
├── preparar_dados.py
├── treinamento.py
├── avaliacao.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```