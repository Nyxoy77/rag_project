"""
Configuration settings for the RAG system
"""
import os
from dotenv import load_dotenv


load_dotenv()


OLLAMA_BASE_URL = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
OLLAMA_LLM_MODEL = os.getenv('OLLAMA_LLM_MODEL', 'llama3.2:3b')
OLLAMA_EMBEDDING_MODEL = os.getenv('OLLAMA_EMBEDDING_MODEL', 'nomic-embed-text')


EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384


VECTOR_STORE_TYPE = "chromadb" 
CHROMA_PERSIST_DIRECTORY = "./data/chroma_db"
FAISS_INDEX_PATH = "./data/faiss_index"


CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MAX_RETRIEVE_DOCS = 3


MAX_CONTEXT_LENGTH = 4000
TEMPERATURE = 0.1 
MAX_TOKENS = 500


PDF_DATA_DIR = "./data/pdfs"


PAGE_TITLE = "Local RAG System"
PAGE_ICON = ""
LAYOUT = "wide"


SYSTEM_PROMPT = """You are a helpful AI assistant. Use the provided context to answer questions accurately.
If the context doesn't contain enough information to answer the question, say so clearly and then provide
general knowledge to help the user. Always be honest about what information comes from the provided context
versus your general knowledge."""

NO_CONTEXT_MESSAGE = "I couldn't find relevant information in the uploaded documents for your question."

# File size limits
MAX_FILE_SIZE_MB = 50