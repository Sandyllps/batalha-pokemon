
"""
preparar_dados.py
-----------------
Responsável pela leitura, análise exploratória, limpeza e preparação dos dados.

Pode ser executado sozinho para ver a análise exploratória:
    python preparar_dados.py
"""

from pathlib import Path

import pandas as pd

# Caminhos relativos à pasta do projeto (funcionam em qualquer computador)
PASTA_PROJETO = Path(__file__).resolve().parent
PASTA_DADOS = PASTA_PROJETO / "dados"
ARQUIVO_POKEMON = PASTA_DADOS / "pokemon.csv"
ARQUIVO_COMBATES = PASTA_DADOS / "combats.csv"

# Os seis atributos numéricos usados no treinamento
ATRIBUTOS = ["HP", "Attack", "Defense", "Sp. Atk", "Sp. Def", "Speed"]

# Nomes das 12 variáveis de entrada: 6 do primeiro Pokémon + 6 do segundo
COLUNAS_ENTRADA = [f"P1_{a}" for a in ATRIBUTOS] + [f"P2_{a}" for a in ATRIBUTOS]


def carregar_dados():
    """Lê os dois arquivos CSV e devolve dois DataFrames."""
    if not ARQUIVO_POKEMON.exists() or not ARQUIVO_COMBATES.exists():
        raise FileNotFoundError(
            "Arquivos não encontrados. Coloque pokemon.csv e combats.csv na pasta 'dados/'."
        )
    pokemon = pd.read_csv(ARQUIVO_POKEMON)
    combates = pd.read_csv(ARQUIVO_COMBATES)
    return pokemon, combates


def analise_exploratoria(pokemon, combates):
    """Mostra no terminal as informações básicas das duas bases."""
    print("=" * 60)
    print("ANÁLISE EXPLORATÓRIA")
    print("=" * 60)

    for nome, tabela in [("pokemon.csv", pokemon), ("combats.csv", combates)]:
        print(f"\n--- {nome} ---")
        print("Primeiros registros:")
        print(tabela.head())
        print(f"\nLinhas: {tabela.shape[0]} | Colunas: {tabela.shape[1]}")
        print("\nTipos de dados:")
        print(tabela.dtypes)
        print("\nValores ausentes por coluna:")
        print(tabela.isna().sum())
        print(f"\nLinhas totalmente duplicadas: {tabela.duplicated().sum()}")

    # Pokémon sem nome (não pode aparecer na interface)
    sem_nome = pokemon[pokemon["Name"].isna()]
    print(f"\nPokémon sem nome: {len(sem_nome)} -> IDs {sem_nome['#'].tolist()}")
    print("Observação: 'Type 2' vazio é normal (Pokémon com apenas um tipo).")

    # Confrontos repetidos ou invertidos (mesma dupla, em qualquer ordem)
    dupla = criar_chave_dupla(combates)
    print(f"\nDuplas diferentes: {dupla.nunique()}")
    print(f"Confrontos cuja dupla já apareceu antes (repetidos ou invertidos): "
          f"{dupla.duplicated().sum()}")

    # Pokémon que nunca lutaram
    ids_em_combate = set(combates["First_pokemon"]) | set(combates["Second_pokemon"])
    nunca_lutaram = sorted(set(pokemon["#"]) - ids_em_combate)
    print(f"Pokémon que não aparecem em nenhum confronto: {len(nunca_lutaram)}")


def criar_chave_dupla(combates):
    """Cria um identificador da dupla, independente da ordem.
    Ex.: (10 x 25) e (25 x 10) recebem a mesma chave '10-25'."""
    menor = combates[["First_pokemon", "Second_pokemon"]].min(axis=1)
    maior = combates[["First_pokemon", "Second_pokemon"]].max(axis=1)
    return menor.astype(str) + "-" + maior.astype(str)


def limpar_combates(pokemon, combates):
    """Remove confrontos inválidos e linhas totalmente duplicadas."""
    total_inicial = len(combates)
    ids_validos = set(pokemon["#"])

    # 1) IDs que não existem em pokemon.csv
    id_invalido = (
        ~combates["First_pokemon"].isin(ids_validos)
        | ~combates["Second_pokemon"].isin(ids_validos)
    )

    # 2) Vencedor que não é nenhum dos dois participantes
    vencedor_invalido = (
        (combates["Winner"] != combates["First_pokemon"])
        & (combates["Winner"] != combates["Second_pokemon"])
    )

    # 3) Pokémon lutando contra ele mesmo
    mesmo_pokemon = combates["First_pokemon"] == combates["Second_pokemon"]

    invalidos = id_invalido | vencedor_invalido | mesmo_pokemon

    print("\n--- Verificação de registros inválidos ---")
    print(f"IDs não encontrados em pokemon.csv: {id_invalido.sum()}")
    print(f"Vencedor diferente dos dois participantes: {vencedor_invalido.sum()}")
    print(f"Pokémon contra ele mesmo: {mesmo_pokemon.sum()}")
    print(f"Confrontos inválidos removidos: {invalidos.sum()}")

    # Remove os confrontos inválidos
    combates_validos = combates.loc[~invalidos].copy()

    # Remove somente as linhas totalmente duplicadas
    duplicados = combates_validos.duplicated()
    print(f"Linhas totalmente duplicadas removidas: {duplicados.sum()}")

    combates_limpos = (
        combates_validos
        .drop_duplicates()
        .reset_index(drop=True)
    )

    print(f"Total inicial: {total_inicial}")
    print(f"Total após a limpeza: {len(combates_limpos)}")

    return combates_limpos


def montar_base_modelo(pokemon, combates):
    """Junta os atributos dos dois Pokémon a cada confronto e cria a variável-alvo.

    Retorna:
        X      -> DataFrame com as 12 variáveis de entrada
        y      -> Série com o alvo (1 = primeiro vence, 0 = segundo vence)
        grupos -> chave da dupla, usada para separar treino e teste sem vazamento
    """
    atributos = pokemon[["#"] + ATRIBUTOS]

    # Atributos do primeiro Pokémon (prefixo P1_)
    p1 = atributos.rename(columns={"#": "First_pokemon",
                                   **{a: f"P1_{a}" for a in ATRIBUTOS}})
    # Atributos do segundo Pokémon (prefixo P2_)
    p2 = atributos.rename(columns={"#": "Second_pokemon",
                                   **{a: f"P2_{a}" for a in ATRIBUTOS}})

    base = combates.merge(p1, on="First_pokemon", how="left")
    base = base.merge(p2, on="Second_pokemon", how="left")

    # Variável-alvo: 1 se o vencedor for o primeiro Pokémon, 0 se for o segundo
    base["alvo"] = (base["Winner"] == base["First_pokemon"]).astype(int)

    X = base[COLUNAS_ENTRADA]          # nomes, IDs e Winner ficam de fora
    y = base["alvo"]
    grupos = criar_chave_dupla(base)
    return X, y, grupos


def preparar_tudo(mostrar_analise=True):
    """Executa todas as etapas e devolve X, y e grupos prontos para o treino."""
    pokemon, combates = carregar_dados()
    if mostrar_analise:
        analise_exploratoria(pokemon, combates)
    combates_limpos = limpar_combates(pokemon, combates)
    X, y, grupos = montar_base_modelo(pokemon, combates_limpos)

    print("\n--- Distribuição da variável-alvo ---")
    contagem = y.value_counts().sort_index()
    print(f"0 (segundo Pokémon vence): {contagem[0]} ({contagem[0] / len(y):.2%})")
    print(f"1 (primeiro Pokémon vence): {contagem[1]} ({contagem[1] / len(y):.2%})")
    print(f"\nBase final: {X.shape[0]} confrontos x {X.shape[1]} variáveis de entrada")
    return X, y, grupos


def pokemon_disponiveis():
    """Lista de Pokémon que podem ser escolhidos na interface (com nome e atributos)."""
    pokemon, _ = carregar_dados()
    validos = pokemon.dropna(subset=["Name"] + ATRIBUTOS).copy()
    removidos = pokemon[~pokemon.index.isin(validos.index)]
    return validos, removidos


if __name__ == "__main__":
    preparar_tudo(mostrar_analise=True)