
"""
app.py
------
Interface web (Streamlit) do projeto Batalha Pokémon.
Os modelos NÃO são treinados aqui: eles são apenas carregados da pasta 'modelos/'.

Execução:
    streamlit run app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preparar_dados import ATRIBUTOS, COLUNAS_ENTRADA, pokemon_disponiveis

PASTA_PROJETO = Path(__file__).resolve().parent
PASTA_MODELOS = PASTA_PROJETO / "modelos"
PASTA_RESULTADOS = PASTA_PROJETO / "resultados"

ARQUIVOS_MODELOS = {
    "Árvore de Decisão": "arvore_decisao.joblib",
    "Naive Bayes": "naive_bayes.joblib",
    "Regressão Logística": "regressao_logistica.joblib",
}
CORES = {"Árvore de Decisão": "#D9483B", "Naive Bayes": "#3B6FB6",
         "Regressão Logística": "#E0A21B"}

# 12 Pokémon em destaque (nomes exatamente como aparecem no CSV)
DESTAQUES = ["Pikachu", "Charizard", "Bulbasaur", "Squirtle", "Gengar", "Mewtwo",
             "Eevee", "Gyarados", "Snorlax", "Lucario", "Dragonite", "Arcanine"]

# Endereço das imagens (artes oficiais hospedadas no projeto público PokeAPI)
URL_IMAGEM = ("https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/"
              "pokemon/other/official-artwork/{}.png")

st.set_page_config(page_title="Batalha Pokémon", page_icon="⚡", layout="centered")

# CSS simples: cartões claros, bordas suaves e botão principal destacado
st.markdown("""
<style>
.block-container {max-width: 900px; padding-top: 2rem;}
h1 {color: #2F5DA8; text-align: center; margin-bottom: 0;}
.subtitulo {text-align: center; color: #6b6b6b; letter-spacing: .08em;
            font-size: .85rem; text-transform: uppercase; margin-bottom: 1rem;}
.cartao {border: 1px solid #e6e6e6; border-radius: 14px; background: #fff;
         padding: 10px; text-align: center;}
.cartao img {width: 100%; max-width: 220px; aspect-ratio: 1; object-fit: contain;}
.nome {font-weight: 600; margin-top: 4px;}
.tipos {font-size: .8rem; color: #777;}
.resultado {display: flex; justify-content: space-between; align-items: center;
            border-bottom: 1px solid #eee; padding: 10px 2px;}
.selo {border-radius: 999px; padding: 3px 12px; font-size: .85rem; font-weight: 600;}
.prob {font-size: .8rem; color: #777;}
div.stButton > button[kind="primary"] {width: 100%; padding: .7rem; font-size: 1.05rem;}
</style>
""", unsafe_allow_html=True)


# ----------------- dados e modelos -----------------------------------
def numero_pokedex(tabela):
    """Converte o ID do CSV no número da Pokédex nacional, usado só para a imagem.
    O CSV inclui formas Mega, Primal e formas alternativas com IDs próprios;
    essas formas reutilizam a imagem da forma base."""
    numeros, contador, base = {}, 0, ""
    for _, linha in tabela.iterrows():
        nome = linha["Name"] if isinstance(linha["Name"], str) else ""
        primeira_palavra = nome.split()[0].replace("DeoxysAttack", "Deoxys") if nome else ""
        variante = (nome.startswith(("Mega ", "Primal ")) or nome.endswith(" Rotom")
                    or (primeira_palavra == base and " " in nome))
        if not variante:
            contador += 1
            base = primeira_palavra
        numeros[linha["#"]] = contador
    return numeros


@st.cache_data
def carregar_pokemon():
    validos, removidos = pokemon_disponiveis()
    from preparar_dados import carregar_dados
    todos, _ = carregar_dados()
    pokedex = numero_pokedex(todos)
    validos["pokedex"] = validos["#"].map(pokedex)
    return validos.set_index("#"), removidos


@st.cache_resource
def carregar_modelos():
    modelos = {}
    for nome, arquivo in ARQUIVOS_MODELOS.items():
        caminho = PASTA_MODELOS / arquivo
        if not caminho.exists():
            return None
        modelos[nome] = joblib.load(caminho)
    return modelos


try:
    pokemon, pokemon_removidos = carregar_pokemon()
except FileNotFoundError as erro:
    st.error(str(erro))
    st.stop()

modelos = carregar_modelos()
if modelos is None:
    st.error("Modelos não encontrados. Execute antes: `python treinamento.py` "
             "e `python avaliacao.py`.")
    st.stop()


def rotulo(id_pokemon):
    """Texto exibido nos campos de seleção. O ID diferencia formas alternativas."""
    return f"{pokemon.loc[id_pokemon, 'Name']}  (#{id_pokemon})"


def cartao_pokemon(id_pokemon, mostrar_atributos=False):
    """Monta o HTML de um cartão com imagem, nome e tipos."""
    linha = pokemon.loc[id_pokemon]
    tipos = linha["Type 1"] + (f" / {linha['Type 2']}" if isinstance(linha["Type 2"], str) else "")
    html = (f'<div class="cartao"><img src="{URL_IMAGEM.format(linha["pokedex"])}" '
            f'alt="{linha["Name"]}"><div class="nome">{linha["Name"]}</div>'
            f'<div class="tipos">{tipos}</div>')
    if mostrar_atributos:
        valores = " · ".join(f"{a} {linha[a]}" for a in ATRIBUTOS)
        html += f'<div class="tipos" style="margin-top:4px">{valores}</div>'
    return html + "</div>"


# -------------------- cabeçalho -----------------------------------
st.markdown("<h1>⚡ Batalha Pokémon</h1>", unsafe_allow_html=True)
st.markdown('<div class="subtitulo">Sistema Inteligente de Previsão de Vencedores</div>',
            unsafe_allow_html=True)
st.write("Escolha dois Pokémon. O sistema busca os seis atributos de cada um "
         "(HP, Ataque, Defesa, Ataque Especial, Defesa Especial e Velocidade) na base "
         "`pokemon.csv` e envia esses dados a três modelos de aprendizado de máquina: Árvore de Decisão, Naive Bayes e Regressão Logística, "
         "que fazem previsões independentes sobre o vencedor.")

# Valores iniciais dos campos de seleção
ids_por_nome = {nome: i for i, nome in pokemon["Name"].items()}
if "primeiro" not in st.session_state:
    st.session_state.primeiro = ids_por_nome["Pikachu"]
    st.session_state.segundo = ids_por_nome["Charizard"]


def escolher(campo, id_pokemon):
    st.session_state[campo] = id_pokemon
    st.session_state.pop("resultado", None)


# ------------------ destaques ----------------------------------
st.subheader("1. Escolha os combatentes")
st.caption("Use os botões para escolher combatentes para a 1º ou o 2º posição.")

for inicio in range(0, 12, 4):
    colunas = st.columns(4)
    for coluna, nome in zip(colunas, DESTAQUES[inicio:inicio + 4]):
        id_p = ids_por_nome[nome]
        with coluna:
            st.markdown(cartao_pokemon(id_p), unsafe_allow_html=True)
            b1, b2 = st.columns(2)
            b1.button("1º", key=f"a_{id_p}", on_click=escolher, args=("primeiro", id_p),
                      use_container_width=True)
            b2.button("2º", key=f"b_{id_p}", on_click=escolher, args=("segundo", id_p),
                      use_container_width=True)

st.markdown("**Ou procure qualquer Pokémon da base**")
opcoes = list(pokemon.index)
c1, c2 = st.columns(2)

c1.selectbox(
    "Primeiro Pokémon",
    opcoes,
    key="primeiro",
    format_func=rotulo,
    filter_mode="contains"
)

c2.selectbox(
    "Segundo Pokémon",
    opcoes,
    key="segundo",
    format_func=rotulo,
    filter_mode="contains"
)

st.caption(f"{len(pokemon)} Pokémon disponíveis. "
           f"{len(pokemon_removidos)} registro(s) da base ficou(aram) de fora por não ter "
           f"nome (ID {', '.join(map(str, pokemon_removidos['#']))}). "
           "Na base, o primeiro Pokémon do confronto ataca primeiro, então a ordem "
           "da escolha influencia a previsão.")

id1, id2 = st.session_state.primeiro, st.session_state.segundo
mesmo = id1 == id2

# --------------------------- simulação ------------------------------------
c1, c_vs, c2 = st.columns([5, 1, 5])
c1.markdown(cartao_pokemon(id1, mostrar_atributos=True), unsafe_allow_html=True)
c_vs.markdown("<h3 style='text-align:center;margin-top:90px'>VS</h3>",
              unsafe_allow_html=True)
c2.markdown(cartao_pokemon(id2, mostrar_atributos=True), unsafe_allow_html=True)

if mesmo:
    st.warning("Escolha dois Pokémon diferentes para simular a batalha.")

if st.button("Simular batalha", type="primary", disabled=mesmo, use_container_width=True):
    # Monta a linha de entrada com os 12 atributos, na mesma ordem do treino
    valores = list(pokemon.loc[id1, ATRIBUTOS]) + list(pokemon.loc[id2, ATRIBUTOS])
    entrada = pd.DataFrame([valores], columns=COLUNAS_ENTRADA)
    resultado = {}
    for nome, modelo in modelos.items():
        prob = modelo.predict_proba(entrada)[0]  # [prob. 2º vence, prob. 1º vence]
        resultado[nome] = {"classe": int(modelo.predict(entrada)[0]),
                           "p1": prob[1], "p2": prob[0]}
    st.session_state.resultado = {"ids": (id1, id2), "previsoes": resultado}

res = st.session_state.get("resultado")
if res and res["ids"] == (id1, id2):
    nome1, nome2 = pokemon.loc[id1, "Name"], pokemon.loc[id2, "Name"]
    st.subheader("2. Previsões dos três modelos")
    for algoritmo, r in res["previsoes"].items():
        vencedor = nome1 if r["classe"] == 1 else nome2
        cor = CORES[algoritmo]
        st.markdown(
            f'<div class="resultado"><div><b>{algoritmo}</b><br>'
            f'<span class="prob">{nome1}: {r["p1"]:.1%} · {nome2}: {r["p2"]:.1%}</span></div>'
            f'<span class="selo" style="background:{cor}22;color:{cor}">'
            f'{vencedor} vence</span></div>', unsafe_allow_html=True)

    vencedores = {r["classe"] for r in res["previsoes"].values()}
    if len(vencedores) > 1:
        st.info("Os modelos discordaram nesta batalha. Cada previsão é independente; "
                "não há votação entre eles.")
    st.caption("As previsões seguem os padrões da base de dados, gerada por um simulador "
               "simplificado. Não representam fielmente as batalhas dos jogos oficiais.")
    

# -----------------métricas----------------------
st.divider()
st.subheader("3. Avaliação dos modelos")
st.write("Desempenho geral no conjunto de teste (20% dos confrontos, que os modelos "
         "não viram no treinamento). Não se refere à batalha simulada acima.")

arquivo_metricas = PASTA_RESULTADOS / "metricas_modelos.csv"
if not arquivo_metricas.exists():
    st.error("Resultados não encontrados. Execute `python avaliacao.py`.")
    st.stop()

metricas = pd.read_csv(arquivo_metricas)
matrizes = pd.read_csv(PASTA_RESULTADOS / "matrizes_confusao.csv")
colunas_metricas = ["Acurácia", "Precisão", "Recall", "F1-Score", "AUC-ROC"]

st.markdown("**Tabela comparativa**")
st.dataframe(metricas.style.format({c: "{:.2f}%" for c in colunas_metricas}),
             hide_index=True, use_container_width=True)

st.markdown("**Gráfico comparativo das métricas**")
st.image(str(PASTA_RESULTADOS / "comparacao_metricas.png"))

st.markdown("**Matrizes de confusão**")
st.caption("Linhas = classe real · Colunas = classe prevista · "
           "Classe positiva (1) = vitória do 1º Pokémon")
st.image(str(PASTA_RESULTADOS / "matrizes_confusao.png"))

st.markdown("**Curva ROC**")
st.image(str(PASTA_RESULTADOS / "curva_roc.png"), width=520)

arquivo_relatorio = PASTA_RESULTADOS / "relatorio_por_classe.csv"
if arquivo_relatorio.exists():
    st.markdown("**Relatório por classe**")
    relatorio = pd.read_csv(arquivo_relatorio)
    st.dataframe(relatorio.style.format({c: "{:.2f}%" for c in ["Precisão", "Recall", "F1-Score"]}),
                 hide_index=True, use_container_width=True)

arquivo_prof = PASTA_RESULTADOS / "escolha_profundidade.csv"
if arquivo_prof.exists():
    st.markdown("**Escolha da profundidade da Árvore (validação cruzada no treino)**")
    st.dataframe(pd.read_csv(arquivo_prof), hide_index=True, use_container_width=True)


# --------------------análise------------------
st.subheader("Análise dos resultados")


def melhores(coluna):
    """Devolve o(s) modelo(s) com o maior valor em uma métrica (considera empates)."""
    maximo = metricas[coluna].max()
    nomes = metricas.loc[metricas[coluna] == maximo, "Algoritmo"].tolist()
    return " e ".join(nomes), maximo


linhas_texto = []
for coluna in colunas_metricas:
    nome, valor = melhores(coluna)
    linhas_texto.append(f"- **{coluna}:** maior valor obtido por {nome} ({valor:.2f}%).")
st.markdown("\n".join(linhas_texto))

vencedores_metricas = {melhores(c)[0] for c in colunas_metricas}
if len(vencedores_metricas) == 1:
    st.markdown(f"Neste conjunto de teste, **{vencedores_metricas.pop()}** obteve o maior "
                "valor nas cinco métricas.")
else:
    st.markdown("Nenhum modelo foi superior em todas as métricas; o desempenho variou "
                "conforme o critério.")

texto_matrizes = []
for _, m in matrizes.iterrows():
    erros = m["FP"] + m["FN"]
    texto_matrizes.append(
        f"- **{m['Algoritmo']}:** {m['VP']} vitórias do 1º e {m['VN']} vitórias do 2º "
        f"acertadas; {m['FP']} falsos positivos e {m['FN']} falsos negativos "
        f"({erros} erros no total).")
st.markdown("**O que as matrizes de confusão mostram**\n\n" + "\n".join(texto_matrizes))

st.markdown("""
**Diferenças entre os algoritmos**

- **Árvore de Decisão:** apresentou o melhor resultado. O modelo consegue combinar diferentes condições dos atributos dos dois Pokémon para chegar a uma previsão.
- **Regressão Logística:** teve um resultado intermediário. Ela combina os atributos com pesos para calcular a probabilidade de vitória, mas tem mais dificuldade para representar relações mais complexas entre eles.
- **Naive Bayes:** apresentou o menor desempenho. Uma das características desse algoritmo é considerar os atributos independentes entre si dentro de cada classe. Como alguns atributos podem estar relacionados, essa hipótese pode ter influenciado o resultado.

**Limitações**

- Os confrontos vêm de um simulador simplificado e não reproduzem todas as regras dos jogos oficiais, como tipos, golpes, níveis e habilidades.
- Foram utilizados apenas seis atributos: HP, Attack, Defense, Sp. Atk, Sp. Def e Speed. Tipo, geração e lendário ficaram de fora.
- Os resultados dependem da divisão utilizada para treinamento e teste (`random_state=42`). Com outra divisão, os valores podem mudar.
""")