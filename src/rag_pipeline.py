"""
Main RAG pipeline that orchestrates all components
"""
import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from .pdf_processor import PDFProcessor
from .embeddings import EmbeddingGenerator
from .vector_store import VectorStoreManager
from .llm_interface import create_llm_interface

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RAGPipeline:
    """Main RAG pipeline class that orchestrates all components"""

    def __init__(self, 
                 vector_store_type: str = "chromadb",
                 embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
                 llm_model: str = "phi:2.7b",
                 chunk_size: int = 1000,
                 chunk_overlap: int = 200,
                 max_retrieve_docs: int = 3,
                 use_mock_llm: bool = False,
                 **kwargs):

        self.vector_store_type = vector_store_type
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.chunk_size = chunk_size or 700
        self.chunk_overlap = chunk_overlap or 120
        self.max_retrieve_docs = 3

        # Initialize components
        self.pdf_processor = None
        self.embedding_generator = None
        self.vector_store = None
        self.llm_interface = None

        # System prompt
        self.system_prompt = """You are a helpful AI assistant. Use the provided context to answer questions accurately.
If the context doesn't contain enough information to answer the question, say so clearly and then provide
general knowledge to help the user. Always be honest about what information comes from the provided context
versus your general knowledge."""

        self._initialize_components(use_mock_llm, **kwargs)

    def _initialize_components(self, use_mock_llm: bool, **kwargs):
        """Initialize all RAG components"""
        try:
            # Initialize PDF processor
            logger.info("Initializing PDF processor...")
            self.pdf_processor = PDFProcessor(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )

            # Initialize embedding generator
            logger.info("Initializing embedding generator...")
            self.embedding_generator = EmbeddingGenerator(
                model_name=self.embedding_model
            )

            # Initialize vector store
            logger.info("Initializing vector store...")
            vector_store_kwargs = {}
            if self.vector_store_type == "chromadb":
                vector_store_kwargs = {
                    "persist_directory": kwargs.get("persist_directory", "./data/chroma_db"),
                    "collection_name": kwargs.get("collection_name", "documents")
                }
            elif self.vector_store_type == "faiss":
                vector_store_kwargs = {
                    "index_path": kwargs.get("index_path", "./data/faiss_index"),
                    "embedding_dim": self.embedding_generator.get_embedding_dimension()
                }

            self.vector_store = VectorStoreManager(
                store_type=self.vector_store_type,
                **vector_store_kwargs
            )

            # Initialize LLM interface
            logger.info("Initializing LLM interface...")
            llm_kwargs = {
                "model_name": self.llm_model,
                "temperature": kwargs.get("temperature", 0.1),
                "max_tokens": kwargs.get("max_tokens", 500)
            }

            self.llm_interface = create_llm_interface(
                use_mock=use_mock_llm,
                **llm_kwargs
            )

            logger.info("RAG pipeline initialized successfully!")

        except Exception as e:
            logger.error(f"Failed to initialize RAG components: {str(e)}")
            raise

    def ingest_pdfs_from_directory(self, pdf_directory: str) -> bool:
        """Ingest all PDFs from a directory"""
        try:
            logger.info(f"Ingesting PDFs from {pdf_directory}")

            # Check if directory exists
            if not os.path.exists(pdf_directory):
                logger.error(f"Directory not found: {pdf_directory}")
                return False

            # Process PDFs
            documents = self.pdf_processor.process_pdfs_from_directory(pdf_directory)

            if not documents:
                logger.warning("No documents were processed")
                return False

            # Generate embeddings
            logger.info("Generating embeddings...")
            texts = [doc["content"] for doc in documents]
            embeddings = self.embedding_generator.generate_embeddings(texts)

            # Store in vector database
            logger.info("Storing documents in vector database...")
            self.vector_store.add_documents(documents, embeddings)

            logger.info(f"Successfully ingested {len(documents)} document chunks")
            return True

        except Exception as e:
            logger.error(f"Failed to ingest PDFs: {str(e)}")
            return False

    def ingest_single_pdf(self, pdf_path: str) -> bool:
        """Ingest a single PDF file"""
        try:
            logger.info(f"Ingesting PDF: {pdf_path}")

            # Process PDF
            documents = self.pdf_processor.process_single_pdf(pdf_path)

            if not documents:
                logger.warning("No content extracted from PDF")
                return False

            # Generate embeddings
            logger.info("Generating embeddings...")
            texts = [doc["content"] for doc in documents]
            embeddings = self.embedding_generator.generate_embeddings(texts)

            # Store in vector database
            logger.info("Storing documents in vector database...")
            self.vector_store.add_documents(documents, embeddings)

            logger.info(f"Successfully ingested {len(documents)} document chunks from {pdf_path}")
            return True

        except Exception as e:
            logger.error(f"Failed to ingest PDF {pdf_path}: {str(e)}")
            return False

    def query(self, question: str, return_sources: bool = False) -> Dict[str, Any]:
        """Query the RAG system"""
        try:
            logger.info(f"Processing query: {question[:100]}...")

            # Generate query embedding
            query_embedding = self.embedding_generator.generate_query_embedding(question)

            # Retrieve relevant documents
            retrieved_docs = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=self.max_retrieve_docs
            )

            logger.info(f"Retrieved {len(retrieved_docs)} relevant documents")

            # Generate response using LLM
            response = self.llm_interface.generate_response_with_context(
                query=question,
                context_documents=retrieved_docs,
                system_message=self.system_prompt
            )

            result = {
                "question": question,
                "answer": response,
                "num_sources": len(retrieved_docs)
            }

            if return_sources:
                result["sources"] = retrieved_docs

            logger.info("Query processed successfully")
            return result

        except Exception as e:
            logger.error(f"Failed to process query: {str(e)}")
            return {
                "question": question,
                "answer": f"Sorry, I encountered an error while processing your question: {str(e)}",
                "num_sources": 0,
                "error": str(e)
            }

    def stream_query(self, question: str):
        """Stream the response to a query"""
        try:
            logger.info(f"Streaming query: {question[:100]}...")

            # Generate query embedding
            query_embedding = self.embedding_generator.generate_query_embedding(question)

            # Retrieve relevant documents
            retrieved_docs = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=self.max_retrieve_docs
            )

            # Build context
            context_text = self.llm_interface._build_context(retrieved_docs)

            # Create prompt
            if context_text:
                prompt = f"""Context:
{context_text}

Question: {question}

Please answer the question based on the provided context. If the context doesn't contain enough information to fully answer the question, say so clearly and provide what information you can from your general knowledge."""
            else:
                prompt = f"""Question: {question}

I don't have any specific context documents for this question. Please provide a helpful answer based on your general knowledge."""

            # Stream response
            for chunk in self.llm_interface.stream_response(prompt, self.system_prompt):
                yield chunk

        except Exception as e:
            logger.error(f"Failed to stream query response: {str(e)}")
            yield f"Error: {str(e)}"

    def get_system_status(self) -> Dict[str, Any]:
        """Get system status and information"""
        try:
            # Vector store info
            vector_store_info = self.vector_store.get_info()

            # LLM model info
            if hasattr(self.llm_interface, 'check_model_availability'):
                llm_info = self.llm_interface.check_model_availability()
            else:
                llm_info = {"requested_model": "mock", "is_available": True}

            return {
                "status": "operational",
                "vector_store": vector_store_info,
                "llm_model": llm_info,
                "embedding_model": {
                    "name": self.embedding_model,
                    "dimension": self.embedding_generator.get_embedding_dimension()
                },
                "configuration": {
                    "chunk_size": self.chunk_size,
                    "chunk_overlap": self.chunk_overlap,
                    "max_retrieve_docs": self.max_retrieve_docs
                }
            }

        except Exception as e:
            logger.error(f"Failed to get system status: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }

    def clear_vector_store(self) -> bool:
        """Clear all documents from the vector store"""
        try:
            self.vector_store.clear()
            logger.info("Vector store cleared successfully")
            return True
        except Exception as e:
            logger.error(f"Failed to clear vector store: {str(e)}")
            return False

    def update_system_prompt(self, new_prompt: str):
        """Update the system prompt"""
        self.system_prompt = new_prompt
        logger.info("System prompt updated")

    def add_documents_from_text(self, texts: List[str], metadatas: List[Dict[str, Any]]) -> bool:
        """Add documents directly from text (without PDF processing)"""
        try:
            if len(texts) != len(metadatas):
                raise ValueError("Number of texts must match number of metadatas")

            # Create document format
            documents = []
            for text, metadata in zip(texts, metadatas):
                # Split text into chunks if needed
                if len(text) > self.chunk_size:
                    chunks = self.pdf_processor.split_text_into_chunks(text)
                    for i, chunk in enumerate(chunks):
                        doc_metadata = metadata.copy()
                        doc_metadata["chunk_id"] = i
                        doc_metadata["total_chunks"] = len(chunks)
                        documents.append({
                            "content": chunk,
                            "metadata": doc_metadata
                        })
                else:
                    documents.append({
                        "content": text,
                        "metadata": metadata
                    })

            # Generate embeddings
            texts_to_embed = [doc["content"] for doc in documents]
            embeddings = self.embedding_generator.generate_embeddings(texts_to_embed)

            # Store in vector database
            self.vector_store.add_documents(documents, embeddings)

            logger.info(f"Successfully added {len(documents)} text documents")
            return True

        except Exception as e:
            logger.error(f"Failed to add text documents: {str(e)}")
            return False

if __name__ == "__main__":
    # Test RAG pipeline
    print("Testing RAG Pipeline...")

    try:
        # Initialize with mock LLM for testing
        rag = RAGPipeline(
            vector_store_type="chromadb",
            use_mock_llm=True,  # Use mock for testing
            chunk_size=500,
            chunk_overlap=100
        )

        print("RAG Pipeline initialized successfully")

        # Test system status
        status = rag.get_system_status()
        print(f"System status: {status['status']}")

        # Test adding text documents
        test_texts = [
            "This is a document about machine learning and artificial intelligence.",
            "Python is a popular programming language for data science and AI development.",
            "Vector databases are essential for similarity search and retrieval systems."
        ]

        test_metadata = [
            {"source": "ml_doc.txt", "topic": "machine_learning"},
            {"source": "python_doc.txt", "topic": "programming"},
            {"source": "vector_db_doc.txt", "topic": "databases"}
        ]

        success = rag.add_documents_from_text(test_texts, test_metadata)
        if success:
            print("Test documents added successfully")

            # Test query
            result = rag.query("What is machine learning?", return_sources=True)
            print(f"Query result: {result['answer'][:100]}...")

        print("RAG Pipeline test completed successfully")

    except Exception as e:
        print(f"RAG Pipeline test failed: {e}")
