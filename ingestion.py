"""Étapes 1 à 3 du pipeline : chargement, parsing/prétraitement et chunking."""
import re
import unicodedata
from pathlib import Path

import pymupdf
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import CHUNK_OVERLAP, CHUNK_SIZE, DATA_DIR


# ---------- 1. Loading ----------
def load_documents(data_dir: Path = DATA_DIR) -> list[dict]:
    """Charge chaque PDF du dossier data/ et renvoie une liste de pages brutes."""
    pages = []
    for pdf_path in sorted(data_dir.glob("*.pdf")):
        with pymupdf.open(pdf_path) as doc:
            for page_number, page in enumerate(doc, start=1):
                pages.append({
                    "source": pdf_path.name,
                    "page": page_number,
                    "text": page.get_text(),
                })
    return pages


# ---------- 2. Parsing & Preprocessing ----------
def clean_text(text: str) -> str:
    """Nettoie le texte extrait d'une page PDF."""
    # Tampon arXiv vertical de la 1re page (ex. "arXiv:1706.03762v7 [cs.CL] 2 Aug 2023")
    text = re.sub(r"arXiv:\S+\s+\[[^\]]+\]\s+\d{1,2} \w{3} \d{4}", " ", text)
    # Ligatures (ﬁ, ﬂ...) et caractères de compatibilité -> forme standard
    text = unicodedata.normalize("NFKC", text)
    # Trémas mal extraits : "Universit¨at" -> "Universität"
    text = re.sub(r"¨\s?([aeiouAEIOU])", lambda m: unicodedata.normalize("NFC", m.group(1) + "̈"), text)
    # Guillemets typographiques -> guillemets simples
    text = text.replace("”", '"').replace("“", '"')
    # Mots coupés en fin de ligne : "repre-\nsentations" -> "representations"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # Retours à la ligne et espaces multiples -> un seul espace
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess(pages: list[dict]) -> list[dict]:
    """Applique clean_text à toutes les pages et supprime les pages vides."""
    cleaned = []
    for page in pages:
        text = clean_text(page["text"])
        if len(text) > 50:  # ignore les pages quasi vides
            cleaned.append({**page, "text": text})
    return cleaned


# ---------- 3. Chunking & Metadata ----------
def split_into_chunks(pages: list[dict]) -> list[dict]:
    """Découpe chaque page en chunks et associe les métadonnées (source, page, id)."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", ". ", " ", ""],
        keep_separator="end",
    )
    chunks = []
    for page in pages:
        for i, piece in enumerate(splitter.split_text(page["text"])):
            chunks.append({
                "id": f"{Path(page['source']).stem}_p{page['page']}_c{i}",
                "source": page["source"],
                "page": page["page"],
                "text": piece.strip(),
            })
    return chunks
