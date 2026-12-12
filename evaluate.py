"""Exécute les 5 tests de la fiche-réponse et affiche question, chunks récupérés et réponse.

Usage : python evaluate.py
"""
from indexing import load_index
from rag import generate_answer

TESTS = [
    ("T1 : explicite", "Combien de têtes d'attention utilise le modèle Transformer de base ?"),
    ("T2 : explicite", "Quelle stratégie de pooling SBERT utilise-t-elle par défaut ?"),
    ("T3 : multi-passages", "Quelle est la différence entre les architectures CBOW et Skip-gram ?"),
    ("T4 : reformulation", "Pourquoi BERT est-il trop lent pour retrouver les phrases les plus similaires dans une grande collection ?"),
    ("T5 : absente", "Combien de paramètres possède le modèle GPT-3 ?"),
]


def main():
    index, chunks = load_index()
    for name, question in TESTS:
        result = generate_answer(question, index, chunks)
        print(f"\n{'=' * 80}\n{name} | {question}")
        for n, c in enumerate(result["retrieved"], start=1):
            print(f"  [{n}] {c['source']} p.{c['page']} (score {c['score']:.3f}) : {c['text'][:100]}...")
        print(f"\nRéponse : {result['answer']}")
        print(f"Sources : {', '.join(result['sources']) or 'aucune'}")


if __name__ == "__main__":
    main()
