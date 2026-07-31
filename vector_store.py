"""
Vector Store
=============
ChromaDB-based vector storage for document chunks.
Handles chunking, embedding, storage, and retrieval.
"""

import json
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple

logger = logging.getLogger(__name__)


class TextChunker:
    """Split documents into overlapping chunks for retrieval, respecting paragraph boundaries."""

    def __init__(self, chunk_size: int = 200, chunk_overlap: int = 40, min_chunk_size: int = 50):
        """
        Args:
            chunk_size: Target words per chunk
            chunk_overlap: Overlap in words between consecutive chunks
            min_chunk_size: Skip chunks with fewer words than this
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_size = min_chunk_size

    def chunk_text(self, text: str, metadata: Optional[Dict] = None) -> List[Dict]:
        """Split text into overlapping chunks with metadata, respecting paragraph boundaries.

        Args:
            text: The text to chunk
            metadata: Base metadata to attach to each chunk

        Returns:
            List of dicts with 'text', 'metadata' keys
        """
        if not text.strip():
            return []

        # Split into paragraphs (double newline)
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = []
        chunk_index = 0

        for para in paragraphs:
            words = para.split()
            if not words:
                continue

            # If paragraph is short enough, make it a single chunk
            if len(words) <= self.chunk_size:
                chunk_text = para
                # Create chunk metadata
                chunk_meta = dict(metadata) if metadata else {}
                chunk_meta.update({
                    "chunk_index": chunk_index,
                    "word_count": len(words),
                })
                # Generate deterministic ID based on source, page, chunk index, and text
                chunk_id = hashlib.sha256(
                    (
                        f"{chunk_meta.get('source', 'unknown')}:"
                        f"{chunk_meta.get('page_number', 'unknown')}:"
                        f"{chunk_index}:{chunk_text}"
                    ).encode("utf-8")
                ).hexdigest()
                chunks.append({
                    "id": chunk_id,
                    "text": chunk_text,
                    "metadata": chunk_meta,
                })
                chunk_index += 1
            else:
                # Paragraph too long, split into overlapping chunks
                start = 0
                while start < len(words):
                    end = start + self.chunk_size
                    chunk_words = words[start:end]

                    if len(chunk_words) < self.min_chunk_size and chunks:
                        # Skip tiny trailing chunk unless it's the first chunk
                        break

                    chunk_text = " ".join(chunk_words)
                    # Create chunk metadata
                    chunk_meta = dict(metadata) if metadata else {}
                    chunk_meta.update({
                        "chunk_index": chunk_index,
                        "word_start": start,
                        "word_end": min(end, len(words)),
                        "word_count": len(chunk_words),
                    })
                    # Generate deterministic ID based on source, page, chunk index, and text
                    chunk_id = hashlib.sha256(
                        (
                            f"{chunk_meta.get('source', 'unknown')}:"
                            f"{chunk_meta.get('page_number', 'unknown')}:"
                            f"{chunk_index}:{chunk_text}"
                        ).encode("utf-8")
                    ).hexdigest()
                    chunks.append({
                        "id": chunk_id,
                        "text": chunk_text,
                        "metadata": chunk_meta,
                    })
                    chunk_index += 1

                    start += self.chunk_size - self.chunk_overlap

        return chunks


class VectorStore:
    """ChromaDB-based vector store for document storage and retrieval."""

    def __init__(self, config=None, embedding_model=None):
        if config is None:
            from config import get_config
            config = get_config()

        self.config = config.vector_store
        self.embedding_model = embedding_model
        self.chunker = TextChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            min_chunk_size=self.config.min_chunk_size,
        )
        self._collection = None
        self._client = None

    def _get_client(self):
        """Get or create ChromaDB client."""
        if self._client is None:
            import chromadb

            persist_dir = self.config.persist_dir
            Path(persist_dir).mkdir(parents=True, exist_ok=True)

            self._client = chromadb.PersistentClient(path=persist_dir)
            logger.info(f"[OK] ChromaDB client initialized at: {persist_dir}")

        return self._client

    def _get_collection(self):
        """Get or create the document collection."""
        if self._collection is None:
            client = self._get_client()
            self._collection = client.get_or_create_collection(
                name=self.config.collection_name,
                metadata={"hnsw:space": "cosine"},  # Use cosine similarity
            )
            count = self._collection.count()
            logger.info(f"[OK] Collection '{self.config.collection_name}' ({count} documents)")

        return self._collection

    def _get_embedding_model(self):
        """Get or create the embedding model."""
        if self.embedding_model is None:
            from embedding_model import EmbeddingModel
            self.embedding_model = EmbeddingModel()
        return self.embedding_model

    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict]] = None,
        source_files: Optional[List[str]] = None,
    ) -> int:
        """Add documents to the vector store.
        
        Each document is chunked, embedded, and stored.
        
        Args:
            texts: List of document texts
            metadatas: Optional metadata for each document
            source_files: Optional source filenames
            
        Returns:
            Number of chunks added
        """
        collection = self._get_collection()
        embed_model = self._get_embedding_model()

        all_chunks = []

        for i, text in enumerate(texts):
            meta = {}
            if metadatas and i < len(metadatas):
                meta = dict(metadatas[i])
            if source_files and i < len(source_files):
                meta.setdefault("source", source_files[i])

            chunks = self.chunker.chunk_text(text, metadata=meta)
            all_chunks.extend(chunks)

        if not all_chunks:
            logger.warning("[WARN] No chunks to add")
            return 0

        logger.info(f"[BOX] Adding {len(all_chunks)} chunks to vector store...")

        # Batch process
        batch_size = 100
        total_added = 0

        for batch_start in range(0, len(all_chunks), batch_size):
            batch = all_chunks[batch_start: batch_start + batch_size]

            ids = [c["id"] for c in batch]
            texts_batch = [c["text"] for c in batch]
            metas = [c["metadata"] for c in batch]

            # Ensure all metadata values are strings (ChromaDB requirement)
            clean_metas = []
            for m in metas:
                clean = {}
                for k, v in m.items():
                    if isinstance(v, (str, int, float, bool)):
                        clean[k] = v
                    else:
                        clean[k] = str(v)
                clean_metas.append(clean)

            # Check which IDs already exist in the collection to avoid re-embedding
            try:
                existing = collection.get(ids=ids, include=[])  # only fetch IDs
                existing_ids = set(existing['ids']) if existing['ids'] else set()
            except Exception:
                # If get fails (e.g., collection empty), assume none exist
                existing_ids = set()

            # Filter out existing chunks
            new_ids = []
            new_texts = []
            new_metas = []
            for cid, ctext, cmeta in zip(ids, texts_batch, clean_metas):
                if cid not in existing_ids:
                    new_ids.append(cid)
                    new_texts.append(ctext)
                    new_metas.append(cmeta)

            if not new_ids:
                logger.debug(f"[SKIP] All {len(ids)} chunks already exist in store")
                continue

            # Generate embeddings for new chunks only
            embeddings = embed_model.encode(new_texts, show_progress=False)

            # Add new chunks
            collection.add(
                ids=new_ids,
                embeddings=embeddings.tolist(),
                documents=new_texts,
                metadatas=new_metas,
            )

            total_added += len(new_ids)

        logger.info(f"[OK] Added {total_added} chunks (total in store: {collection.count()})")
        return total_added

    def add_from_extracted(self, extracted_text_dir: Optional[str] = None) -> int:
        """Add all extracted text files to the vector store.
        
        Reads .txt files from the extracted_text directory and adds them.
        """
        if extracted_text_dir is None:
            from config import EXTRACTED_TEXT_DIR
            extracted_text_dir = str(EXTRACTED_TEXT_DIR)

        text_dir = Path(extracted_text_dir)
        txt_files = sorted(text_dir.glob("*.txt"))

        if not txt_files:
            logger.warning(f"[WARN] No .txt files found in {text_dir}")
            return 0

        logger.info(f"[FILE] Found {len(txt_files)} extracted text files")

        texts = []
        metadatas = []
        source_files = []

        for txt_file in txt_files:
            # New page manifests preserve the location required to show the user
            # a screenshot of the source page. Older extracted text files still
            # work through the document-level fallback below.
            page_manifest_file = txt_file.with_suffix(".pages.json")
            if page_manifest_file.exists():
                try:
                    manifest = json.loads(page_manifest_file.read_text(encoding="utf-8"))
                    source = manifest.get("source", txt_file.stem)
                    pdf_relative_path = manifest.get("pdf_relative_path")
                    page_count = 0

                    for page in manifest.get("pages", []):
                        page_text = str(page.get("text", "")).strip()
                        if not page_text:
                            continue

                        page_meta = {
                            "source": source,
                            "page_number": int(page.get("page_number", 0)),
                        }
                        if pdf_relative_path:
                            page_meta["pdf_relative_path"] = str(pdf_relative_path)

                        texts.append(page_text)
                        metadatas.append(page_meta)
                        source_files.append(source)
                        page_count += 1

                    if page_count:
                        continue
                except (OSError, ValueError, json.JSONDecodeError) as exc:
                    logger.warning(f"Could not read page manifest for {txt_file.name}: {exc}")

            text = txt_file.read_text(encoding="utf-8")
            texts.append(text)
            source_files.append(txt_file.stem)

            # Try to load corresponding metadata
            meta_file = txt_file.with_suffix(".json")
            if meta_file.exists():
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                metadatas.append(meta)
            else:
                metadatas.append({"source": txt_file.stem})

        return self.add_documents(texts, metadatas, source_files)

    def query(
        self,
        query_text: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """Query the vector store for relevant documents.
        
        Args:
            query_text: The query string
            top_k: Number of results to return
            min_score: Minimum similarity score (0-1)
            where: Optional metadata filter
            
        Returns:
            List of dicts with 'text', 'metadata', 'score' keys
        """
        collection = self._get_collection()
        embed_model = self._get_embedding_model()

        k = top_k or self.config.default_top_k
        threshold = min_score or self.config.min_similarity_score

        # Encode query
        query_embedding = embed_model.encode(query_text, show_progress=False)

        # Search
        kwargs = {
            "query_embeddings": query_embedding.tolist(),
            "n_results": k,
        }
        if where:
            kwargs["where"] = where

        results = collection.query(**kwargs)

        # Format results
        formatted = []
        if results["ids"] and results["ids"][0]:
            for i in range(len(results["ids"][0])):
                # ChromaDB returns distances; for cosine, similarity = 1 - distance
                distance = results["distances"][0][i] if results["distances"] else 0
                score = 1 - distance  # Convert distance to similarity

                if score >= threshold:
                    formatted.append({
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                        "score": score,
                        "id": results["ids"][0][i],
                    })

        return formatted

    def clear(self):
        """Clear all documents from the collection."""
        client = self._get_client()
        try:
            client.delete_collection(self.config.collection_name)
            self._collection = None
            logger.info(f"[OK] Cleared collection '{self.config.collection_name}'")
        except Exception:
            logger.warning(f"Collection '{self.config.collection_name}' doesn't exist")

    def stats(self) -> Dict:
        """Get vector store statistics."""
        collection = self._get_collection()
        return {
            "collection_name": self.config.collection_name,
            "total_documents": collection.count(),
            "persist_dir": self.config.persist_dir,
        }


# ============================================================================
# CLI Entry Point
# ============================================================================
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Vector store operations")
    parser.add_argument(
        "--action",
        choices=["build", "query", "stats", "clear"],
        default="stats",
        help="Action to perform",
    )
    parser.add_argument("--query", type=str, help="Query text (for query action)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results")
    args = parser.parse_args()

    store = VectorStore()

    if args.action == "build":
        store.add_from_extracted()

    elif args.action == "query":
        query_text = args.query or input("Enter query: ")
        results = store.query(query_text, top_k=args.top_k)
        logger.info(f"\n[SEARCH] Results for: '{query_text}'")
        for i, r in enumerate(results):
            logger.info(f"\n--- Result {i+1} (score: {r['score']:.3f}) ---")
            logger.info(f"Source: {r['metadata'].get('source', 'unknown')}")
            logger.info(f"Text: {r['text'][:300]}...")

    elif args.action == "stats":
        s = store.stats()
        logger.info(f"\n[STATS] Vector Store Stats:")
        for k, v in s.items():
            logger.info(f"  {k}: {v}")

    elif args.action == "clear":
        store.clear()
