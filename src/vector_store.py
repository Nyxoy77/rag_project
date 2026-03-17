"""
Vector store management using ChromaDB and FAISS (robust IDs, reset, thresholds, bias)
"""
import os
import json
import time
import hashlib
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def make_doc_id(source: str, idx: int, content: str) -> str:
    """
    Stable, unique ID per chunk to avoid collisions and stale cache reuse.
    Combines source filename, local index, and a short hash of content.
    """
    h = hashlib.sha1((source + str(idx) + content[:128]).encode("utf-8")).hexdigest()[:12]
    return f"{source}:{idx}:{h}"


class ChromaVectorStore:
    """Vector store implementation using ChromaDB"""

    def __init__(self, persist_directory: str = "./data/chroma_db", collection_name: str = "documents"):
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        self.client = None
        self.collection = None
        self._initialize_client()

    def _initialize_client(self):
        """Initialize ChromaDB client"""
        try:
            import chromadb

            # Create directory if it doesn't exist
            os.makedirs(self.persist_directory, exist_ok=True)

            # Initialize persistent client
            self.client = chromadb.PersistentClient(path=self.persist_directory)

            # Create or get collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )

            logger.info(f"ChromaDB initialized with collection: {self.collection_name}")

        except ImportError:
            logger.error("ChromaDB not found. Install with: pip install chromadb")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {str(e)}")
            raise

    def reset(self):
        """Delete and recreate the collection (hard reset)"""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            logger.info(f"Collection '{self.collection_name}' reset successfully")
        except Exception as e:
            logger.error(f"Failed to reset collection: {str(e)}")
            raise

    def add_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray):
        """Add documents with embeddings to the vector store"""
        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")

        try:
            # Prepare data for ChromaDB
            texts = [doc["content"] for doc in documents]
            metadatas = [doc["metadata"] for doc in documents]
            ids = [
                make_doc_id(
                    source=md.get("source", "unknown"),
                    idx=md.get("chunk_id", i),
                    content=texts[i]
                )
                for i, md in enumerate(metadatas)
            ]
            embeddings_list = embeddings.tolist()

            # Add to collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings_list,
                documents=texts,
                metadatas=metadatas
            )

            logger.info(f"Added {len(documents)} documents to ChromaDB")

        except Exception as e:
            logger.error(f"Failed to add documents to ChromaDB: {str(e)}")
            raise

    def search(self, query_embedding: np.ndarray, top_k: int = 5,
               min_similarity: float = 0.28,
               keyword_bias: Optional[str] = None,
               header_bonus: bool = True,
               return_raw_candidates: bool = False) -> List[Dict[str, Any]]:
        """
        Query collection and return filtered, re-ranked docs.
        - min_similarity: cosine threshold (sim = 1 - dist from Chroma)
        - keyword_bias: if provided, boost similarity for occurrences in chunk text
        - header_bonus: small boost if chunk starts with a header marker ('#')
        - return_raw_candidates: if True, logs raw candidates before filtering (debug)
        """
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                include=["documents", "metadatas", "distances"]
            )
            items = []
            docs0 = results.get("documents", [[]])[0]
            metas0 = results.get("metadatas", [[]])[0]
            dists0 = results.get("distances", [[]])[0]

            for i in range(len(docs0)):
                doc = docs0[i]
                meta = metas0[i] if i < len(metas0) else {}
                dist = dists0[i] if i < len(dists0) else 1.0
                sim = 1 - float(dist)  # cosine similarity from distance
                items.append({
                    "content": doc,
                    "metadata": meta,
                    "distance": float(dist),
                    "similarity": sim
                })

            if return_raw_candidates:
                for it in items:
                    head = it["content"][:60].replace("\n", " ")
                    logger.info(f"[RAW] sim={it['similarity']:.3f} src={it['metadata'].get('source')} head={head!r}")

            # Filter by similarity threshold
            filtered = [it for it in items if it["similarity"] >= min_similarity]

            # Optional keyword bias
            if keyword_bias:
                kb = keyword_bias.lower()
                for it in filtered:
                    text = it["content"].lower()
                    score = text.count(kb)
                    it["similarity"] += 0.05 * score

            # Optional header bonus
            if header_bonus:
                for it in filtered:
                    t = it["content"].lstrip()
                    if t.startswith("#"):  # section chunks
                        it["similarity"] += 0.05

            # Sort by boosted similarity descending
            filtered.sort(key=lambda x: x["similarity"], reverse=True)
            return filtered

        except Exception as e:
            logger.error(f"Failed to search ChromaDB: {str(e)}")
            raise

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the collection"""
        try:
            count = self.collection.count()
            return {
                "name": self.collection_name,
                "document_count": count,
                "persist_directory": self.persist_directory
            }
        except Exception as e:
            logger.error(f"Failed to get collection info: {str(e)}")
            return {}

    def clear_collection(self):
        """Clear all documents from the collection"""
        try:
            self.reset()
            logger.info("Collection cleared successfully")
        except Exception as e:
            logger.error(f"Failed to clear collection: {str(e)}")
            raise


class FAISSVectorStore:
    """Vector store implementation using FAISS"""

    def __init__(self, index_path: str = "./data/faiss_index", embedding_dim: int = 384):
        self.index_path = index_path
        self.embedding_dim = embedding_dim
        self.index = None
        self.documents: List[str] = []
        self.document_metadata: List[Dict[str, Any]] = []
        self._initialize_index()

    def _initialize_index(self):
        """Initialize FAISS index"""
        try:
            import faiss

            # Create directory if it doesn't exist
            os.makedirs(os.path.dirname(self.index_path), exist_ok=True)

            # Try to load existing index
            if os.path.exists(f"{self.index_path}.index"):
                self._load_index()
            else:
                # Create new index
                self.index = faiss.IndexFlatL2(self.embedding_dim)
                logger.info("Created new FAISS index")

        except ImportError:
            logger.error("FAISS not found. Install with: pip install faiss-cpu")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize FAISS: {str(e)}")
            raise

    def add_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray):
        """Add documents with embeddings to FAISS index"""
        try:
            # Ensure embeddings are float32
            embeddings = embeddings.astype(np.float32)

            # Add embeddings to index
            self.index.add(embeddings)

            # Store documents and metadata
            self.documents.extend([doc["content"] for doc in documents])
            self.document_metadata.extend([doc["metadata"] for doc in documents])

            # Save index
            self._save_index()

            logger.info(f"Added {len(documents)} documents to FAISS index")

        except Exception as e:
            logger.error(f"Failed to add documents to FAISS: {str(e)}")
            raise

    def search(self, query_embedding: np.ndarray, top_k: int = 5,
               min_similarity: Optional[float] = None,
               keyword_bias: Optional[str] = None,
               header_bonus: bool = True) -> List[Dict[str, Any]]:
        """
        Search for similar documents using FAISS.
        Note: FAISS returns L2 distances; if embeddings are normalized, L2 relates to cosine.
        For simplicity, we return raw distance and do optional post-filters heuristically.
        """
        try:
            # Ensure query embedding is float32 and 2D
            query_embedding = query_embedding.astype(np.float32).reshape(1, -1)

            # Search
            distances, indices = self.index.search(query_embedding, top_k)

            # Format results
            results = []
            for distance, idx in zip(distances[0], indices[0]):
                if 0 <= idx < len(self.documents):
                    results.append({
                        "content": self.documents[idx],
                        "metadata": self.document_metadata[idx],
                        "distance": float(distance),
                        # No true cosine available; approximate similarity
                        "similarity": float(max(0.0, 1.0 - distance))  # only meaningful if normalized
                    })

            # Optional heuristic filters similar to Chroma path
            if min_similarity is not None:
                results = [r for r in results if r["similarity"] >= min_similarity]
            if keyword_bias:
                kb = keyword_bias.lower()
                for r in results:
                    r["similarity"] += 0.05 * r["content"].lower().count(kb)
            if header_bonus:
                for r in results:
                    if r["content"].lstrip().startswith("#"):
                        r["similarity"] += 0.05

            results.sort(key=lambda x: x["similarity"], reverse=True)
            logger.info(f"Found {len(results)} similar documents")
            return results

        except Exception as e:
            logger.error(f"Failed to search FAISS index: {str(e)}")
            raise

    def _save_index(self):
        """Save FAISS index and metadata to disk"""
        try:
            import faiss
            faiss.write_index(self.index, f"{self.index_path}.index")
            with open(f"{self.index_path}_documents.json", "w", encoding="utf-8") as f:
                json.dump({
                    "documents": self.documents,
                    "metadata": self.document_metadata
                }, f, ensure_ascii=False, indent=2)
            logger.info("FAISS index and metadata saved")
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {str(e)}")
            raise

    def _load_index(self):
        """Load FAISS index and metadata from disk"""
        try:
            import faiss
            self.index = faiss.read_index(f"{self.index_path}.index")
            with open(f"{self.index_path}_documents.json", "r", encoding="utf-8") as f:
                data = json.load(f)
                self.documents = data["documents"]
                self.document_metadata = data["metadata"]
            logger.info(f"Loaded FAISS index with {len(self.documents)} documents")
        except Exception as e:
            logger.error(f"Failed to load FAISS index: {str(e)}")
            raise

    def get_collection_info(self) -> Dict[str, Any]:
        """Get information about the FAISS index"""
        return {
            "index_path": self.index_path,
            "document_count": len(self.documents),
            "embedding_dimension": self.embedding_dim,
            "index_size": self.index.ntotal if self.index else 0
        }

    def clear_collection(self):
        """Clear all documents from FAISS index"""
        try:
            import faiss
            # Create new empty index
            self.index = faiss.IndexFlatL2(self.embedding_dim)
            self.documents = []
            self.document_metadata = []
            # Remove saved files
            index_file = f"{self.index_path}.index"
            docs_file = f"{self.index_path}_documents.json"
            if os.path.exists(index_file):
                os.remove(index_file)
            if os.path.exists(docs_file):
                os.remove(docs_file)
            logger.info("FAISS index cleared successfully")
        except Exception as e:
            logger.error(f"Failed to clear FAISS index: {str(e)}")
            raise


class VectorStoreManager:
    """Manager class to handle different vector store implementations"""

    def __init__(self, store_type: str = "chromadb", **kwargs):
        self.store_type = store_type.lower()
        if self.store_type == "chromadb":
            self.store = ChromaVectorStore(**kwargs)
        elif self.store_type == "faiss":
            self.store = FAISSVectorStore(**kwargs)
        else:
            raise ValueError(f"Unsupported vector store type: {store_type}")
        logger.info(f"Initialized {self.store_type} vector store")

    def add_documents(self, documents: List[Dict[str, Any]], embeddings: np.ndarray):
        """Add documents to the vector store"""
        return self.store.add_documents(documents, embeddings)

    def search(self, query_embedding: np.ndarray, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        return self.store.search(query_embedding, top_k, **kwargs)

    def get_info(self) -> Dict[str, Any]:
        """Get vector store information"""
        info = self.store.get_collection_info()
        info["store_type"] = self.store_type
        return info

    def clear(self):
        """Clear all documents from the vector store"""
        return self.store.clear_collection()

    def reset(self):
        """Hard reset where supported (Chroma)"""
        if hasattr(self.store, "reset"):
            return self.store.reset()
        else:
            return self.store.clear_collection()


if __name__ == "__main__":
    # Simple smoke test (does not verify cosine correctness)
    print("Testing Vector Store...")

    # Create sample documents
    documents = [
        {"content": "This is about machine learning", "metadata": {"source": "test1.pdf", "chunk_id": 0}},
        {"content": "Python programming language", "metadata": {"source": "test2.pdf", "chunk_id": 0}},
        {"content": "Artificial intelligence research", "metadata": {"source": "test3.pdf", "chunk_id": 0}}
    ]

    # Create sample embeddings
    embeddings = np.random.rand(3, 384).astype(np.float32)

    # Test ChromaDB init
    try:
        print("Testing ChromaDB...")
        chroma_store = VectorStoreManager("chromadb")
        print("ChromaDB initialized")
    except Exception as e:
        print(f"ChromaDB failed: {e}")

    # Test FAISS init
    try:
        print("Testing FAISS...")
        faiss_store = VectorStoreManager("faiss")
        print("FAISS initialized")
    except Exception as e:
        print(f"FAISS failed: {e}")

    print("Vector store tests completed!")
