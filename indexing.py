"""Étapes 4 et 5 du pipeline : embeddings et indexation dans FAISS."""
import json

import faiss
import numpy as np
import ollama

from config import CHUNKS_FILE, EMBEDDING_MODEL, INDEX_DIR, INDEX_FILE


# ---------- 4. Embeddings ----------
def embed_texts(texts: list[str]) -> np.ndarray:
    """Calcule les embeddings avec bge-m3 (Ollama) puis les normalise (L2)."""
    vectors = []
    for start in range(0, len(texts), 32):  # traitement par lots
        batch = texts[start:start + 32]
        vectors.extend(ollama.embed(model=EMBEDDING_MODEL, input=batch)["embeddings"])
    vectors = np.array(vectors, dtype="float32")
    faiss.normalize_L2(vectors)  # vecteurs normalisés -> produit scalaire = similarité cosinus
    return vectors


# ---------- 5. Indexing & Storage ----------
def build_index(chunks: list[dict]) -> faiss.Index:
    """Crée l'index FAISS et le sauvegarde sur disque avec les chunks (métadonnées)."""
    vectors = embed_texts([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])  # recherche exacte par produit scalaire
    index.add(vectors)

    INDEX_DIR.mkdir(exist_ok=True)
    faiss.write_index(index, str(INDEX_FILE))
    CHUNKS_FILE.write_text(json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8")
    return index


def load_index() -> tuple[faiss.Index, list[dict]]:
    """Recharge l'index FAISS et les chunks depuis le disque."""
    index = faiss.read_index(str(INDEX_FILE))
    chunks = json.loads(CHUNKS_FILE.read_text(encoding="utf-8"))
    return index, chunks
