"""Étapes 6 à 8 du pipeline : retrieval, augmentation du contexte et génération."""
import ollama

from config import LLM_MODEL, MIN_SCORE, NO_ANSWER, TOP_K
from indexing import embed_texts

PROMPT_TEMPLATE = """Tu es un assistant documentaire. Réponds à la question en utilisant UNIQUEMENT le contexte ci-dessous.
Règles :
- Réponds en français, de façon claire et concise.
- Cite les passages utilisés avec leur numéro entre crochets, par exemple [1] ou [2].
- Si le contexte ne contient pas la réponse, réponds exactement : "{no_answer}"
- N'invente aucune information.

Contexte :
{context}

Question : {question}

Réponse :"""


# ---------- 6. Retrieval ----------
def retrieve(question: str, index, chunks: list[dict], k: int = TOP_K) -> list[dict]:
    """Vectorise la question et renvoie les Top-k chunks les plus similaires (avec score)."""
    query_vector = embed_texts([question])
    scores, ids = index.search(query_vector, k)
    return [{**chunks[i], "score": float(s)} for s, i in zip(scores[0], ids[0]) if i != -1]


# ---------- 7. Context Augmentation ----------
def build_prompt(question: str, retrieved: list[dict]) -> str:
    """Construit le prompt à partir de la question et des chunks numérotés."""
    context = "\n\n".join(
        f"[{n}] (source : {c['source']}, page {c['page']})\n{c['text']}"
        for n, c in enumerate(retrieved, start=1)
    )
    return PROMPT_TEMPLATE.format(context=context, question=question, no_answer=NO_ANSWER)


# ---------- 8. Answer Generation ----------
def generate_answer(question: str, index, chunks: list[dict], k: int = TOP_K) -> dict:
    """Pipeline complet : retrieval -> prompt -> LLM. Renvoie la réponse, les sources et les chunks."""
    retrieved = retrieve(question, index, chunks, k)

    # Aucun chunk suffisamment proche : on refuse sans appeler le LLM
    if not retrieved or retrieved[0]["score"] < MIN_SCORE:
        return {"answer": NO_ANSWER, "sources": [], "retrieved": retrieved}

    prompt = build_prompt(question, retrieved)
    response = ollama.chat(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0},
    )
    answer = response["message"]["content"].strip()

    # Si le LLM indique que l'information manque, on n'affiche aucune source
    if "informations suffisantes" in answer:
        return {"answer": NO_ANSWER, "sources": [], "retrieved": retrieved}

    sources = []
    for n, c in enumerate(retrieved, start=1):
        label = f"{c['source']} (page {c['page']})"
        if f"[{n}]" in answer and label not in sources:
            sources.append(label)
    if not sources:  # le LLM n'a pas cité de numéro : on affiche tous les passages fournis
        sources = list(dict.fromkeys(f"{c['source']} (page {c['page']})" for c in retrieved))
    return {"answer": answer, "sources": sources, "retrieved": retrieved}
