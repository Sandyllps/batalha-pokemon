"""
avaliacao.py
------------
Avalia os três modelos no MESMO conjunto de teste, calcula as métricas e gera
as tabelas e os gráficos da pasta 'resultados/'.

Execução (depois de rodar treinamento.py):
    python avaliacao.py
"""

from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # gera imagens sem abrir janelas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             roc_curve)

PASTA_PROJETO = Path(__file__).resolve().parent
PASTA_MODELOS = PASTA_PROJETO / "modelos"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados"

# Nome de exibição, arquivo e cor de cada modelo (cores iguais em todos os gráficos)
MODELOS = {
    "Árvore de Decisão": ("arvore_decisao.joblib", "#D9483B"),
    "Naive Bayes": ("naive_bayes.joblib", "#3B6FB6"),
    "Regressão Logística": ("regressao_logistica.joblib", "#E0A21B"),
}
NOMES_CLASSES = ["Vitória do 2º Pokémon", "Vitória do 1º Pokémon"]
METRICAS = ["Acurácia", "Precisão", "Recall", "F1-Score", "AUC-ROC"]


def carregar_modelos_e_teste():
    arquivo_teste = PASTA_MODELOS / "conjunto_teste.joblib"
    if not arquivo_teste.exists():
        raise FileNotFoundError("Execute primeiro: python treinamento.py")
    teste = joblib.load(arquivo_teste)
    modelos = {nome: joblib.load(PASTA_MODELOS / arquivo)
               for nome, (arquivo, _) in MODELOS.items()}
    return modelos, teste["X_teste"], teste["y_teste"]


def calcular_metricas(modelos, X_teste, y_teste):
    linhas, relatorios, matrizes, curvas = [], [], [], {}

    for nome, modelo in modelos.items():
        previsto = modelo.predict(X_teste)
        prob_classe_1 = modelo.predict_proba(X_teste)[:, 1]  # prob. de o 1º vencer

        linhas.append({
            "Algoritmo": nome,
            "Acurácia": accuracy_score(y_teste, previsto) * 100,
            "Precisão": precision_score(y_teste, previsto, pos_label=1) * 100,
            "Recall": recall_score(y_teste, previsto, pos_label=1) * 100,
            "F1-Score": f1_score(y_teste, previsto, pos_label=1) * 100,
            "AUC-ROC": roc_auc_score(y_teste, prob_classe_1) * 100,
        })

        # Matriz: linhas = classe real, colunas = classe prevista (ordem 0, 1)
        vn, fp, fn, vp = confusion_matrix(y_teste, previsto, labels=[0, 1]).ravel()
        matrizes.append({"Algoritmo": nome, "VN": vn, "FP": fp, "FN": fn, "VP": vp})

        # Relatório por classe
        rel = classification_report(y_teste, previsto, target_names=NOMES_CLASSES,
                                    output_dict=True)
        for classe in NOMES_CLASSES:
            relatorios.append({"Algoritmo": nome, "Classe": classe,
                               "Precisão": rel[classe]["precision"] * 100,
                               "Recall": rel[classe]["recall"] * 100,
                               "F1-Score": rel[classe]["f1-score"] * 100,
                               "Suporte": int(rel[classe]["support"])})

        # Pontos da curva ROC
        fpr, tpr, _ = roc_curve(y_teste, prob_classe_1)
        curvas[nome] = (fpr, tpr)

        print(f"\n===== {nome} =====")
        print(classification_report(y_teste, previsto, target_names=NOMES_CLASSES,
                                    digits=4))

    tabela = pd.DataFrame(linhas).round(2)
    return tabela, pd.DataFrame(relatorios).round(2), pd.DataFrame(matrizes), curvas


def grafico_comparacao(tabela):
    """Gráfico de barras agrupadas: 5 métricas x 3 modelos."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    posicoes = np.arange(len(METRICAS))
    largura = 0.26

    for i, (nome, (_, cor)) in enumerate(MODELOS.items()):
        valores = tabela.loc[tabela["Algoritmo"] == nome, METRICAS].values[0]
        barras = ax.bar(posicoes + (i - 1) * largura, valores, largura,
                        label=nome, color=cor)
        ax.bar_label(barras, fmt="%.1f", fontsize=8, padding=2)

    ax.set_xticks(posicoes, METRICAS)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Valor (%)")
    ax.set_title("Comparação das métricas no conjunto de teste")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PASTA_RESULTADOS / "comparacao_metricas.png", dpi=150)
    plt.close(fig)


def grafico_matrizes(matrizes):
    """Três matrizes de confusão lado a lado."""
    fig, eixos = plt.subplots(1, 3, figsize=(15, 4.6))
    rotulos = ["2º vence (0)", "1º vence (1)"]

    for ax, (_, linha) in zip(eixos, matrizes.iterrows()):
        matriz = np.array([[linha["VN"], linha["FP"]], [linha["FN"], linha["VP"]]])
        cor = MODELOS[linha["Algoritmo"]][1]
        mapa = sns.light_palette(cor, as_cmap=True)
        sns.heatmap(matriz, annot=True, fmt="d", cmap=mapa, cbar=False, ax=ax,
                    xticklabels=rotulos, yticklabels=rotulos,
                    annot_kws={"fontsize": 14, "fontweight": "bold"},
                    linewidths=1, linecolor="white")
        ax.set_title(linha["Algoritmo"])
        ax.set_xlabel("Classe prevista")
        ax.set_ylabel("Classe real")

    fig.suptitle("Matrizes de confusão (linhas = real, colunas = previsto)")
    fig.tight_layout()
    fig.savefig(PASTA_RESULTADOS / "matrizes_confusao.png", dpi=150)
    plt.close(fig)


def grafico_roc(curvas, tabela):
    """Uma única figura com as três curvas ROC."""
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for nome, (fpr, tpr) in curvas.items():
        auc = tabela.loc[tabela["Algoritmo"] == nome, "AUC-ROC"].values[0] / 100
        ax.plot(fpr, tpr, color=MODELOS[nome][1], linewidth=2,
                label=f"{nome} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Referência (aleatório)")
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title("Curva ROC dos três modelos")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PASTA_RESULTADOS / "curva_roc.png", dpi=150)
    plt.close(fig)


def avaliar():
    PASTA_RESULTADOS.mkdir(exist_ok=True)
    modelos, X_teste, y_teste = carregar_modelos_e_teste()
    print(f"Conjunto de teste: {len(X_teste)} confrontos")

    tabela, relatorios, matrizes, curvas = calcular_metricas(modelos, X_teste, y_teste)

    # Arquivos lidos pela interface (app.py)
    tabela.to_csv(PASTA_RESULTADOS / "metricas_modelos.csv", index=False)
    relatorios.to_csv(PASTA_RESULTADOS / "relatorio_por_classe.csv", index=False)
    matrizes.to_csv(PASTA_RESULTADOS / "matrizes_confusao.csv", index=False)

    grafico_comparacao(tabela)
    grafico_matrizes(matrizes)
    grafico_roc(curvas, tabela)

    print("\n--- Tabela comparativa (%) ---")
    print(tabela.to_string(index=False))
    print("\nMatrizes de confusão (VN, FP, FN, VP):")
    print(matrizes.to_string(index=False))
    print("\nResultados salvos na pasta 'resultados/'.")


if __name__ == "__main__":
    avaliar()
