"""Interface Streamlit de l'assistant documentaire RAG.

Lancement : streamlit run app.py
"""
import time
from collections import Counter

import pandas as pd
import streamlit as st

from config import (CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL, INDEX_FILE, LLM_MODEL,
                    NO_ANSWER, SOURCES, TOP_K)
from indexing import build_index, load_index
from ingestion import load_documents, preprocess, split_into_chunks
from rag import generate_answer

st.set_page_config(page_title="Assistant documentaire RAG", page_icon=":material/menu_book:", layout="wide")

SUGGESTIONS = {
    "Pooling par défaut de SBERT": "Quelle stratégie de pooling SBERT utilise-t-elle par défaut ?",
    "CBOW ou Skip-gram": "Quelle est la différence entre les architectures CBOW et Skip-gram ?",
    "Pourquoi BERT est lent": "Pourquoi BERT est-il trop lent pour retrouver les phrases les plus similaires "
                              "dans une grande collection ?",
    "Question hors corpus": "Combien de paramètres possède le modèle GPT-3 ?",
}


# ---------- Données (mises en cache) ----------
@st.cache_resource(show_spinner="Construction de l'index (étapes 1 à 5)...")
def get_index():
    """Charge l'index FAISS, ou le construit s'il n'existe pas encore."""
    if not INDEX_FILE.exists():
        build_index(split_into_chunks(preprocess(load_documents())))
    return load_index()


@st.cache_data
def get_pages():
    """Pages brutes et nettoyées (pour la page Corpus et pipeline)."""
    raw = load_documents()
    return raw, preprocess(raw)


index, chunks = get_index()


# ---------- Composants d'affichage ----------
def show_answer(text):
    """Affiche la réponse ; le refus (information absente du corpus) est mis en évidence."""
    if text == NO_ANSWER:
        st.warning(text, icon=":material/search_off:")
    else:
        st.markdown(text)


def show_sources(sources):
    """Affiche les sources (document + page) sous forme de badges."""
    if sources:
        with st.container(horizontal=True):
            for source in sources:
                st.badge(source, icon=":material/description:", color="blue")


def show_retrieved(retrieved, expanded=False):
    """Mode diagnostic : chunks récupérés avec leur score et leurs métadonnées."""
    with st.expander(f"Passages récupérés (Top-{len(retrieved)})", icon=":material/manage_search:", expanded=expanded):
        for n, c in enumerate(retrieved, start=1):
            with st.container(border=True):
                st.markdown(f"**[{n}] {c['source']}** · page {c['page']} · id = `{c['id']}`")
                st.progress(min(c["score"], 1.0), text=f"score = {c['score']:.3f}")
                st.text(c["text"])


# ---------- Page 1 : assistant ----------
def assistant_page():
    messages = st.session_state.setdefault("messages", [])  # historique conservé pendant la session

    st.title("Assistant documentaire", icon=":material/menu_book:")
    st.caption("Posez vos questions sur le Transformer, Sentence-BERT et Word2Vec. "
               "Chaque réponse cite les documents et les pages utilisés.")

    prompt = st.chat_input("Posez votre question sur le corpus")

    # Suggestions affichées tant que la conversation n'a pas commencé
    if not messages:
        suggestions = st.empty()
        with suggestions.container():
            st.subheader("Par où commencer ?")
            picked = st.pills("Suggestions de questions", list(SUGGESTIONS), label_visibility="collapsed")
        if picked:
            prompt = SUGGESTIONS[picked]
        if prompt:
            suggestions.empty()

    for msg in messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "user":
                st.markdown(msg["content"])
                continue
            show_answer(msg["content"])
            show_sources(msg["sources"])
            st.caption(f"Réponse en {msg['seconds']:.0f} s · {len(msg['retrieved'])} passages consultés")
            if st.session_state.diagnostic:
                show_retrieved(msg["retrieved"])

    if prompt:
        messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            result = None
            with st.status(":shimmer[Recherche dans le corpus]", type="compact") as status:
                start = time.time()
                try:
                    result = generate_answer(prompt, index, chunks, k=st.session_state.top_k)
                    seconds = time.time() - start
                    status.update(label=f"Réponse en {seconds:.0f} s · {len(result['retrieved'])} passages consultés",
                                  state="complete")
                except ConnectionError:
                    status.update(label="Ollama est inaccessible", state="error")

            if result is None:
                messages.pop()
                st.error("Impossible de contacter Ollama. Lancez l'application Ollama et vérifiez que les modèles "
                         "bge-m3 et llama3.1:8b sont installés (voir README).", icon=":material/error:")
                st.stop()

            show_answer(result["answer"])
            show_sources(result["sources"])
            if st.session_state.diagnostic:
                show_retrieved(result["retrieved"], expanded=True)

        messages.append({"role": "assistant", "content": result["answer"], "sources": result["sources"],
                         "retrieved": result["retrieved"], "seconds": seconds})


# ---------- Page 2 : corpus et résultats intermédiaires du pipeline ----------
def pipeline_page():
    raw_pages, clean_pages = get_pages()
    pages_per_doc = Counter(p["source"] for p in raw_pages)
    chunks_per_doc = Counter(c["source"] for c in chunks)

    st.title("Corpus et pipeline", icon=":material/account_tree:")
    st.caption("Résultats intermédiaires des étapes 1 à 5 : chargement, nettoyage, chunking, embeddings et index.")

    cols = st.columns(4)
    cols[0].metric("Documents", len(pages_per_doc), border=True)
    cols[1].metric("Pages", len(raw_pages), border=True)
    cols[2].metric("Chunks", len(chunks), border=True)
    cols[3].metric("Dimension des vecteurs", index.d, border=True)

    tab_docs, tab_text, tab_chunks, tab_index = st.tabs([
        ":material/folder_open: Documents", ":material/article: Texte nettoyé",
        ":material/view_agenda: Chunks", ":material/database: Index"])

    with tab_docs:
        st.dataframe(
            pd.DataFrame([{"Document": doc, "Pages": pages_per_doc[doc], "Chunks": chunks_per_doc[doc],
                           "Source": SOURCES.get(doc, "")} for doc in sorted(pages_per_doc)]),
            hide_index=True, column_config={"Source": st.column_config.LinkColumn("Source")},
            alt="Liste des trois documents du corpus avec leur nombre de pages et de chunks")

    with tab_text:
        left, right = st.columns(2)
        doc = left.selectbox("Document", sorted(pages_per_doc))
        page = right.number_input("Page", 1, pages_per_doc[doc], 2)
        before = next(p["text"] for p in raw_pages if p["source"] == doc and p["page"] == page)
        after = next((p["text"] for p in clean_pages if p["source"] == doc and p["page"] == page), "")
        left, right = st.columns(2)
        left.text_area("Texte brut extrait par PyMuPDF", before, height=300, disabled=True)
        right.text_area("Texte après nettoyage", after, height=300, disabled=True)

    with tab_chunks:
        st.caption(f"chunk_size = {CHUNK_SIZE} · chunk_overlap = {CHUNK_OVERLAP} (caractères) · {len(chunks)} chunks")
        choice = st.segmented_control("Document", ["Tous"] + sorted(pages_per_doc), default="Tous")
        table = pd.DataFrame(chunks)[["id", "source", "page", "text"]]
        if choice and choice != "Tous":
            table = table[table["source"] == choice]
        st.dataframe(table, hide_index=True, column_config={"text": st.column_config.TextColumn("text", width="large")},
                     alt="Chunks du corpus avec leur identifiant, leur document, leur page et leur texte")

    with tab_index:
        cols = st.columns(4)
        cols[0].metric("Vecteurs indexés", index.ntotal, border=True)
        cols[1].metric("Dimension", index.d, border=True)
        cols[2].metric("Type d'index FAISS", type(index).__name__, border=True)
        cols[3].metric("Modèle d'embedding", EMBEDDING_MODEL, border=True)
        st.caption("Index et métadonnées sauvegardés dans le dossier index/ (faiss.index et chunks.json).")


# ---------- Navigation et barre latérale ----------
def clear_history():
    st.session_state.messages = []


with st.sidebar:
    st.header("Paramètres")
    st.slider("Nombre de passages (Top-k)", 1, 8, TOP_K, key="top_k",
              help="Nombre de chunks récupérés pour construire le contexte.")
    st.toggle("Mode diagnostic", key="diagnostic", help="Affiche les chunks récupérés pour chaque question.")
    st.button("Nouvelle conversation", icon=":material/add_comment:", width="stretch", on_click=clear_history)
    st.caption(f"LLM : {LLM_MODEL} (Ollama)  \nEmbeddings : {EMBEDDING_MODEL}  \n"
               f"Index : {index.ntotal} vecteurs, dim. {index.d}")

pages = [
    st.Page(assistant_page, title="Assistant", icon=":material/chat:", url_path="assistant", default=True),
    st.Page(pipeline_page, title="Corpus et pipeline", icon=":material/account_tree:", url_path="pipeline"),
]
st.navigation(pages, position="top").run()
