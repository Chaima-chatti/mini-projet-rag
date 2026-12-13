# Mini-projet RAG : assistant documentaire NLP

Application de question-réponse fondée sur le **Retrieval-Augmented Generation (RAG)**.
L'assistant répond en français à des questions sur trois articles de référence du traitement automatique du langage
(Transformer, Sentence-BERT, Word2Vec) et indique les sources utilisées (document + page).

Module : Prompt Engineering & Agentic IA, 5ème année Génie Informatique DS (2026/2027)
Réalisé par : **Chaima Chatti** et **Farah Fassi**

## Corpus (`data/`)

| Document | Pages | Source |
|---|---|---|
| `attention_is_all_you_need.pdf` : *Attention Is All You Need* (Vaswani et al., 2017) | 15 | https://arxiv.org/abs/1706.03762 |
| `sentence_bert.pdf` : *Sentence-BERT* (Reimers & Gurevych, 2019) | 11 | https://arxiv.org/abs/1908.10084 |
| `word2vec.pdf` : *Efficient Estimation of Word Representations in Vector Space* (Mikolov et al., 2013) | 12 | https://arxiv.org/abs/1301.3781 |

Total : 38 pages, PDF avec texte extractible, articles publiés librement sur arXiv.

## Pipeline

| Étape | Fichier | Fonction | Outil |
|---|---|---|---|
| 1. Loading | `ingestion.py` | `load_documents` | PyMuPDF |
| 2. Parsing & Preprocessing | `ingestion.py` | `clean_text`, `preprocess` | regex + unicodedata |
| 3. Chunking & Metadata | `ingestion.py` | `split_into_chunks` | LangChain `RecursiveCharacterTextSplitter` (800 / 150 caractères) |
| 4. Embeddings | `indexing.py` | `embed_texts` | `bge-m3` via Ollama (1024 dim., multilingue) |
| 5. Indexing & Storage | `indexing.py` | `build_index`, `load_index` | FAISS `IndexFlatIP` (cosinus) |
| 6. Retrieval | `rag.py` | `retrieve` | Top-k = 4 |
| 7. Context Augmentation | `rag.py` | `build_prompt`, `PROMPT_TEMPLATE` | |
| 8. Answer Generation | `rag.py` | `generate_answer` | `llama3.1:8b` via Ollama |

Autres fichiers : `config.py` (paramètres), `build_index.py` (construit l'index et affiche les résultats intermédiaires),
`app.py` (interface Streamlit), `evaluate.py` (5 tests de la fiche-réponse).

**Réponse absente du corpus :** si le meilleur score de similarité est inférieur à `MIN_SCORE` (0.50), l'application
répond directement « Je ne dispose pas d'informations suffisantes… » sans appeler le LLM. Sinon, le prompt impose au LLM
de donner cette même phrase quand le contexte ne contient pas la réponse.

## Choix techniques

| Besoin | Choix | Justification |
|---|---|---|
| Interface | Streamlit | Interface de chat en quelques lignes (historique via `session_state`, sidebar pour le mode diagnostic). |
| Parsing PDF | PyMuPDF | Rapide, extrait le texte page par page (numéro de page conservé pour les sources). |
| Chunking | LangChain `RecursiveCharacterTextSplitter` | Coupe de préférence entre deux phrases ; chevauchement de 150 caractères pour ne pas perdre le contexte. |
| Embeddings | `bge-m3` (Ollama) | Multilingue : questions en français, documents en anglais. `nomic-embed-text`, testé d'abord, retrouvait mal les passages anglais. |
| Vector store | FAISS `IndexFlatIP` | Recherche exacte, suffisante pour 196 vecteurs ; index et métadonnées sauvegardés sur disque. |
| LLM | `llama3.1:8b` (Ollama) | Gratuit, local, sans clé API (aucun secret dans le dépôt) ; bon niveau en français. |
| Orchestration | Python simple (sans framework) | Chaque étape du pipeline est une fonction lisible ; plus facile à relire et à tracer qu'une chaîne LangChain. |

## Installation

1. Installer Python 3.10 ou plus récent et [Ollama](https://ollama.com/download).
2. Télécharger les modèles :
   ```bash
   ollama pull bge-m3
   ollama pull llama3.1:8b
   ```
3. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

Aucune clé API n'est nécessaire : tout tourne en local.

## Lancement

```bash
python build_index.py      # étapes 1 à 5 : crée index/faiss.index et index/chunks.json
streamlit run app.py       # interface web (http://localhost:8501)
python evaluate.py         # (optionnel) exécute les 5 tests
```

Si l'index n'existe pas, `app.py` le construit automatiquement au premier lancement.

## Interface

Application Streamlit avec thème clair/sombre (`.streamlit/config.toml`) et navigation en haut de page.

- **Assistant** : zone de question, suggestions de départ, réponse avec ses sources (badges document + page),
  durée de la réponse et historique de la session. Si le corpus ne permet pas de répondre, un message d'avertissement l'indique.
- **Mode diagnostic** (barre latérale) : affiche les Top-k chunks récupérés avec leur score de similarité et leurs métadonnées.
- **Paramètres** (barre latérale) : nombre de passages Top-k (1 à 8) et bouton « Nouvelle conversation ».
- **Corpus et pipeline** : documents chargés, texte brut et texte nettoyé d'une page, liste des chunks, nombre de vecteurs et dimension de l'index.
