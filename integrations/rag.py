"""
Pulsar - RAG (Retrieval Augmented Generation) su documenti locali

Permette al modello di rispondere basandosi su documenti PDF, Word,
Markdown, TXT presenti in una cartella locale.

Richiede: pip install chromadb sentence-transformers pypdf python-docx

Uso:
    from integrations.rag import RAGEngine

    rag = RAGEngine("~/Documenti")
    rag.index()  # indicizza i file
    context = rag.search("cos'è il Machine Learning?")
"""

import os
import logging
import hashlib
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".py", ".json", ".csv"}


def check_dependencies() -> dict[str, bool]:
    """Controlla dipendenze opzionali per RAG."""
    deps = {}
    for pkg in ["chromadb", "sentence_transformers", "pypdf", "docx"]:
        try:
            __import__(pkg)
            deps[pkg] = True
        except ImportError:
            deps[pkg] = False
    return deps


def _read_txt(path: Path) -> str:
    """Legge file di testo."""
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_pdf(path: Path) -> str:
    """Estrae testo da PDF."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception as e:
        logger.warning(f"Errore lettura PDF {path}: {e}")
        return ""


def _read_docx(path: Path) -> str:
    """Estrae testo da Word."""
    try:
        from docx import Document
        doc = Document(str(path))
        return "\n".join(p.text for p in doc.paragraphs)
    except Exception as e:
        logger.warning(f"Errore lettura DOCX {path}: {e}")
        return ""


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Divide il testo in chunk sovrapposti."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks


class RAGEngine:
    """
    Engine RAG locale: indicizza documenti e recupera contesto rilevante.

    Esempio:
        rag = RAGEngine("~/Documenti")
        rag.index()
        ctx = rag.search("cos'è Python?", k=3)
        print(ctx)
    """

    def __init__(self, docs_dir: str, db_path: Optional[str] = None):
        self.docs_dir = Path(docs_dir).expanduser()
        self.db_path = db_path or str(Path.home() / ".pulsar" / "rag_db")
        self._collection = None

    def _get_collection(self):
        """Inizializza ChromaDB."""
        try:
            import chromadb
            client = chromadb.PersistentClient(path=self.db_path)
            return client.get_or_create_collection(
                name="pulsar_docs",
                metadata={"hnsw:space": "cosine"}
            )
        except ImportError:
            raise RuntimeError(
                "chromadb non installato. "
                "Installa con: pip install chromadb sentence-transformers"
            )

    def _get_embedder(self):
        """Inizializza il modello di embedding."""
        try:
            from sentence_transformers import SentenceTransformer
            return SentenceTransformer("all-MiniLM-L6-v2")
        except ImportError:
            raise RuntimeError(
                "sentence-transformers non installato. "
                "Installa con: pip install sentence-transformers"
            )

    def _file_id(self, path: Path) -> str:
        """ID univoco per un file (path + mtime)."""
        stat = path.stat()
        return hashlib.md5(f"{path}{stat.st_mtime}".encode()).hexdigest()

    def index(self, force: bool = False) -> int:
        """
        Indicizza tutti i documenti nella cartella.

        Args:
            force: se True, re-indicizza tutto anche se già presente

        Returns:
            Numero di chunk aggiunti
        """
        if not self.docs_dir.exists():
            raise FileNotFoundError(f"Cartella non trovata: {self.docs_dir}")

        collection = self._get_collection()
        embedder = self._get_embedder()

        files = [
            f for f in self.docs_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        if not files:
            logger.warning(f"Nessun documento trovato in {self.docs_dir}")
            return 0

        total_chunks = 0
        for file in files:
            file_id = self._file_id(file)

            # Controlla se già indicizzato
            if not force:
                existing = collection.get(where={"file_id": file_id}, limit=1)
                if existing["ids"]:
                    continue

            # Leggi il file
            ext = file.suffix.lower()
            if ext == ".pdf":
                text = _read_pdf(file)
            elif ext == ".docx":
                text = _read_docx(file)
            else:
                text = _read_txt(file)

            if not text.strip():
                continue

            # Dividi in chunk
            chunks = _chunk_text(text)
            if not chunks:
                continue

            # Genera embedding e aggiungi
            embeddings = embedder.encode(chunks).tolist()
            ids = [f"{file_id}_{i}" for i in range(len(chunks))]
            metadatas = [
                {"file": str(file), "file_id": file_id, "chunk": i}
                for i in range(len(chunks))
            ]

            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=chunks,
                metadatas=metadatas
            )

            total_chunks += len(chunks)
            logger.info(f"Indicizzato: {file.name} ({len(chunks)} chunk)")

        return total_chunks

    def search(self, query: str, k: int = 5) -> str:
        """
        Cerca i chunk più rilevanti per la query.

        Args:
            query: domanda o testo da cercare
            k: numero di risultati da restituire

        Returns:
            Stringa con i chunk rilevanti (da usare come contesto)
        """
        collection = self._get_collection()
        embedder = self._get_embedder()

        query_embedding = embedder.encode([query]).tolist()
        results = collection.query(
            query_embeddings=query_embedding,
            n_results=k,
            include=["documents", "metadatas", "distances"]
        )

        if not results["documents"] or not results["documents"][0]:
            return ""

        context_parts = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            if dist < 0.8:  # filtra risultati poco rilevanti
                file_name = Path(meta["file"]).name
                context_parts.append(f"[Da: {file_name}]\n{doc}")

        return "\n\n---\n\n".join(context_parts)

    def stats(self) -> dict:
        """Ritorna statistiche sull'indice."""
        try:
            collection = self._get_collection()
            count = collection.count()
            return {"chunks": count, "db_path": self.db_path}
        except Exception as e:
            return {"error": str(e)}


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Uso: python -m integrations.rag <cartella_documenti>")
        sys.exit(1)

    deps = check_dependencies()
    missing = [k for k, v in deps.items() if not v]
    if missing:
        print(f"Dipendenze mancanti: {missing}")
        print("Installa con: pip install chromadb sentence-transformers pypdf python-docx")
        sys.exit(1)

    rag = RAGEngine(sys.argv[1])
    print(f"Indicizzazione di {sys.argv[1]}...")
    n = rag.index()
    print(f"Aggiunti {n} chunk.")
    print(f"Stats: {rag.stats()}")
