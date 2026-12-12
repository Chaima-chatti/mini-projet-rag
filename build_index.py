"""Construit l'index : exécute les étapes 1 à 5 du pipeline et affiche les résultats intermédiaires.

Usage : python build_index.py
"""
from collections import Counter

from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBEDDING_MODEL
from indexing import build_index
from ingestion import load_documents, preprocess, split_into_chunks


def main():
    pages = load_documents()
    print("=== 1. Loading ===")
    for source, n in Counter(p["source"] for p in pages).items():
        print(f"  {source} : {n} pages")

    pages = preprocess(pages)
    print("\n=== 2. Parsing & Preprocessing ===")
    print(f"  {len(pages)} pages conservées. Extrait ({pages[1]['source']}, page {pages[1]['page']}) :")
    print("  " + pages[1]["text"][:400] + "...")

    chunks = split_into_chunks(pages)
    print("\n=== 3. Chunking & Metadata ===")
    print(f"  chunk_size={CHUNK_SIZE}, chunk_overlap={CHUNK_OVERLAP} (caractères) -> {len(chunks)} chunks")
    for c in chunks[:2]:
        print(f"  {c}")

    index = build_index(chunks)
    print("\n=== 4-5. Embeddings & Indexing ===")
    print(f"  Modèle : {EMBEDDING_MODEL} | dimension : {index.d} | vecteurs indexés : {index.ntotal}")
    print(f"  Type d'index : {type(index).__name__}")


if __name__ == "__main__":
    main()
