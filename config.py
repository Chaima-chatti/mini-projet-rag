"""Paramètres globaux du projet RAG."""
from pathlib import Path

ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
INDEX_DIR = ROOT_DIR / "index"
INDEX_FILE = INDEX_DIR / "faiss.index"
CHUNKS_FILE = INDEX_DIR / "chunks.json"

# Chunking (unité : caractères)
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150

# Modèles (exécutés en local avec Ollama : aucune clé API nécessaire)
EMBEDDING_MODEL = "bge-m3"  # multilingue : question en français, documents en anglais
LLM_MODEL = "llama3.1:8b"

# Retrieval
TOP_K = 4
# En dessous de ce score cosinus, on considère que le corpus ne contient pas la réponse
MIN_SCORE = 0.50

NO_ANSWER = "Je ne dispose pas d'informations suffisantes dans le corpus pour répondre à cette question."

# Liste des documents du corpus et leur source publique
SOURCES = {
    "attention_is_all_you_need.pdf": "https://arxiv.org/abs/1706.03762",
    "sentence_bert.pdf": "https://arxiv.org/abs/1908.10084",
    "word2vec.pdf": "https://arxiv.org/abs/1301.3781",
}
