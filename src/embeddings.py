"""
Text embedding generation module using Sentence Transformers
"""
import numpy as np
from sentence_transformers import SentenceTransformer
from typing import List, Union
import logging
from pathlib import Path
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class EmbeddingGenerator:
    """Generates embeddings for text using Sentence Transformers"""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.embedding_dimension = None
        self._load_model()

    def _load_model(self):
        """Load the sentence transformer model"""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)

            # Get embedding dimension by encoding a test sentence
            test_embedding = self.model.encode(["test"])
            self.embedding_dimension = test_embedding.shape[1]

            logger.info(f"Model loaded successfully. Embedding dimension: {self.embedding_dimension}")

        except Exception as e:
            logger.error(f"Failed to load embedding model: {str(e)}")
            raise

    def generate_embeddings(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Generate embeddings for input text(s)"""
        if not self.model:
            raise ValueError("Model not loaded. Call _load_model() first.")

        # Convert single string to list
        if isinstance(texts, str):
            texts = [texts]

        if not texts:
            return np.array([])

        try:
            # Generate embeddings
            embeddings = self.model.encode(texts, 
                                         convert_to_numpy=True, 
                                         show_progress_bar=len(texts) > 10)

            logger.info(f"Generated embeddings for {len(texts)} text(s)")
            return embeddings

        except Exception as e:
            logger.error(f"Failed to generate embeddings: {str(e)}")
            raise

    def generate_query_embedding(self, query: str) -> np.ndarray:
        """Generate embedding for a single query"""
        if not query.strip():
            raise ValueError("Query cannot be empty")

        return self.generate_embeddings(query)[0]

    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this model"""
        return self.embedding_dimension

    def compute_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Compute cosine similarity between two embeddings"""
        # Ensure embeddings are normalized
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return np.dot(embedding1, embedding2) / (norm1 * norm2)

    def find_most_similar(self, query_embedding: np.ndarray, 
                         embeddings: np.ndarray, top_k: int = 5) -> List[int]:
        """Find indices of most similar embeddings to query"""
        if len(embeddings) == 0:
            return []

        # Compute similarities
        similarities = []
        for i, embedding in enumerate(embeddings):
            sim = self.compute_similarity(query_embedding, embedding)
            similarities.append((i, sim))

        # Sort by similarity (descending)
        similarities.sort(key=lambda x: x[1], reverse=True)

        # Return top k indices
        return [idx for idx, _ in similarities[:top_k]]

    def batch_encode_documents(self, documents: List[str], batch_size: int = 32) -> np.ndarray:
        """Encode documents in batches for better performance"""
        if not documents:
            return np.array([])

        all_embeddings = []

        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            batch_embeddings = self.generate_embeddings(batch)
            all_embeddings.append(batch_embeddings)

            logger.info(f"Processed batch {i//batch_size + 1}/{(len(documents) + batch_size - 1) // batch_size}")

        return np.vstack(all_embeddings)

    def save_embeddings(self, embeddings: np.ndarray, filepath: str):
        """Save embeddings to disk"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            np.save(filepath, embeddings)
            logger.info(f"Embeddings saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save embeddings: {str(e)}")
            raise

    def load_embeddings(self, filepath: str) -> np.ndarray:
        """Load embeddings from disk"""
        try:
            embeddings = np.load(filepath)
            logger.info(f"Embeddings loaded from {filepath}")
            return embeddings
        except Exception as e:
            logger.error(f"Failed to load embeddings: {str(e)}")
            raise

class OllamaEmbeddingGenerator:
    """Alternative embedding generator using Ollama's embedding models"""

    def __init__(self, model_name: str = "nomic-embed-text", base_url: str = "http://localhost:11434"):
        self.model_name = model_name
        self.base_url = base_url
        self.client = None
        self._initialize_client()

    def _initialize_client(self):
        """Initialize Ollama client"""
        try:
            import ollama
            self.client = ollama.Client(host=self.base_url)
            logger.info(f"Ollama client initialized with model: {self.model_name}")
        except ImportError:
            logger.error("Ollama package not found. Install with: pip install ollama")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Ollama client: {str(e)}")
            raise

    def generate_embeddings(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Generate embeddings using Ollama"""
        if isinstance(texts, str):
            texts = [texts]

        embeddings = []
        for text in texts:
            try:
                response = self.client.embeddings(model=self.model_name, prompt=text)
                embeddings.append(response['embedding'])
            except Exception as e:
                logger.error(f"Failed to generate embedding for text: {str(e)}")
                raise

        return np.array(embeddings)

    def generate_query_embedding(self, query: str) -> np.ndarray:
        """Generate embedding for a single query using Ollama"""
        return self.generate_embeddings(query)[0]

if __name__ == "__main__":
    # Test the embedding generator
    print("Testing Embedding Generator...")

    generator = EmbeddingGenerator()

    # Test with sample texts
    test_texts = [
        "This is a test document about machine learning.",
        "Python is a great programming language.",
        "Artificial intelligence is transforming the world."
    ]

    embeddings = generator.generate_embeddings(test_texts)
    print(f"Generated embeddings shape: {embeddings.shape}")

    # Test query embedding
    query = "Tell me about programming"
    query_embedding = generator.generate_query_embedding(query)
    print(f"Query embedding shape: {query_embedding.shape}")

    # Test similarity
    most_similar = generator.find_most_similar(query_embedding, embeddings, top_k=2)
    print(f"Most similar documents: {most_similar}")

    print("Embedding generator test completed successfully!")
