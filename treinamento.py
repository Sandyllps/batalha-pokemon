"""
treinamento.py
--------------
Divide os dados em treino (~80%) e teste (~20%), escolhe a profundidade da
Árvore de Decisão com validação cruzada (somente no treino) e treina os três
modelos. Os modelos são salvos na pasta 'modelos/'.

Execução:
    python treinamento.py
"""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from preparar_dados import preparar_tudo

PASTA_PROJETO = Path(__file__).resolve().parent
PASTA_MODELOS = PASTA_PROJETO / "modelos"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados"
SEMENTE = 42  # random_state usado em todo o projeto


def dividir_treino_teste(X, y, grupos):
    """Divisão ~80/20 que:
    - preserva a proporção das classes (estratificada);
    - mantém todas as batalhas da mesma dupla no mesmo conjunto (evita vazamento).
    Usamos 5 dobras e pegamos a primeira como teste (1/5 = 20%)."""
    divisor = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    indices_treino, indices_teste = next(divisor.split(X, y, grupos))
    return indices_treino, indices_teste


def escolher_profundidade(X_treino, y_treino, grupos_treino):
    """Testa várias profundidades com validação cruzada SOMENTE no treino."""
    profundidades = [3, 5, 7, None]
    validacao = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    linhas = []

    print("\n--- Escolha da profundidade da Árvore (validação cruzada no treino) ---")
    for profundidade in profundidades:
        arvore = DecisionTreeClassifier(max_depth=profundidade, random_state=SEMENTE)
        notas = cross_val_score(arvore, X_treino, y_treino, groups=grupos_treino,
                                cv=validacao, scoring="accuracy")
        # Acurácia no próprio treino: ajuda a perceber overfitting
        arvore.fit(X_treino, y_treino)
        acuracia_treino = arvore.score(X_treino, y_treino)

        nome = "Sem limite" if profundidade is None else str(profundidade)
        print(f"max_depth={nome:>10}: validação = {notas.mean():.4f} "
              f"(± {notas.std():.4f}) | treino = {acuracia_treino:.4f}")
        linhas.append({"max_depth": nome,
                       "acuracia_validacao_media": round(notas.mean(), 4),
                       "desvio_padrao": round(notas.std(), 4),
                       "acuracia_treino": round(acuracia_treino, 4),
                       "profundidade_real": arvore.get_depth()})

    tabela = pd.DataFrame(linhas)
    melhor = tabela.loc[tabela["acuracia_validacao_media"].idxmax(), "max_depth"]
    print(f"Profundidade escolhida: {melhor}")
    tabela.to_csv(PASTA_RESULTADOS / "escolha_profundidade.csv", index=False)
    return None if melhor == "Sem limite" else int(melhor)


def treinar_modelos():
    PASTA_MODELOS.mkdir(exist_ok=True)
    PASTA_RESULTADOS.mkdir(exist_ok=True)

    X, y, grupos = preparar_tudo(mostrar_analise=False)
    idx_treino, idx_teste = dividir_treino_teste(X, y, grupos)

    X_treino, y_treino = X.iloc[idx_treino], y.iloc[idx_treino]
    X_teste, y_teste = X.iloc[idx_teste], y.iloc[idx_teste]
    grupos_treino = grupos.iloc[idx_treino]

    # Conferência: nenhuma dupla pode estar nos dois conjuntos
    duplas_em_comum = set(grupos_treino) & set(grupos.iloc[idx_teste])
    print(f"\nTreino: {len(X_treino)} | Teste: {len(X_teste)} "
          f"({len(X_teste) / len(X):.1%}) | Duplas em comum: {len(duplas_em_comum)}")
    print(f"Proporção de vitórias do 1º Pokémon -> treino: {y_treino.mean():.2%} | "
          f"teste: {y_teste.mean():.2%}")

    # 1) Árvore de Decisão (profundidade escolhida por validação cruzada)
    profundidade = escolher_profundidade(X_treino, y_treino, grupos_treino)
    arvore = DecisionTreeClassifier(max_depth=profundidade, random_state=SEMENTE)
    arvore.fit(X_treino, y_treino)

    # 2) Naive Bayes Gaussiano
    naive_bayes = GaussianNB()
    naive_bayes.fit(X_treino, y_treino)

    # 3) Regressão Logística com padronização dentro do Pipeline
    #    (o StandardScaler aprende média e desvio só com os dados de treino)
    regressao = Pipeline([
        ("padronizacao", StandardScaler()),
        ("modelo", LogisticRegression(max_iter=1000, random_state=SEMENTE)),
    ])
    regressao.fit(X_treino, y_treino)

    # Salvando os modelos treinados
    joblib.dump(arvore, PASTA_MODELOS / "arvore_decisao.joblib")
    joblib.dump(naive_bayes, PASTA_MODELOS / "naive_bayes.joblib")
    joblib.dump(regressao, PASTA_MODELOS / "regressao_logistica.joblib")

    # Salvando o conjunto de teste para a avaliação usar exatamente os mesmos dados
    joblib.dump({"X_teste": X_teste, "y_teste": y_teste},
                PASTA_MODELOS / "conjunto_teste.joblib")

    print("\nModelos salvos na pasta 'modelos/'.")


if __name__ == "__main__":
    treinar_modelos()