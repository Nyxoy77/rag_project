# """
# Streamlit web application for the RAG system
# """
# import streamlit as st
# import os
# import tempfile
# import logging
# from pathlib import Path
# from typing import List
# import time

# # Import our RAG components
# from src.rag_pipeline import RAGPipeline
# import config

# # Configure logging
# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# # Configure Streamlit page
# st.set_page_config(
#     page_title=config.PAGE_TITLE,
#     page_icon=config.PAGE_ICON,
#     layout=config.LAYOUT
# )

# def initialize_rag_pipeline():
#     """Initialize RAG pipeline with configuration"""
#     if 'rag_pipeline' not in st.session_state:
#         with st.spinner("Initializing RAG system..."):
#             try:
#                 st.session_state.rag_pipeline = RAGPipeline(
#                     vector_store_type=config.VECTOR_STORE_TYPE,
#                     embedding_model=config.EMBEDDING_MODEL_NAME,
#                     llm_model=config.OLLAMA_LLM_MODEL,
#                     chunk_size=config.CHUNK_SIZE,
#                     chunk_overlap=config.CHUNK_OVERLAP,
#                     max_retrieve_docs=config.MAX_RETRIEVE_DOCS,
#                     use_mock_llm=False,  # Set to True for testing without Ollama
#                     persist_directory=config.CHROMA_PERSIST_DIRECTORY,
#                     temperature=config.TEMPERATURE,
#                     max_tokens=config.MAX_TOKENS
#                 )
#                 st.success("RAG system initialized successfully!")
#                 logger.info("RAG pipeline initialized in Streamlit session")
#             except Exception as e:
#                 st.error(f"Failed to initialize RAG system: {str(e)}")
#                 st.info("Trying with mock LLM for demonstration...")
#                 try:
#                     st.session_state.rag_pipeline = RAGPipeline(
#                         vector_store_type=config.VECTOR_STORE_TYPE,
#                         embedding_model=config.EMBEDDING_MODEL_NAME,
#                         use_mock_llm=True,  # Use mock LLM as fallback
#                         chunk_size=config.CHUNK_SIZE,
#                         chunk_overlap=config.CHUNK_OVERLAP,
#                         max_retrieve_docs=config.MAX_RETRIEVE_DOCS,
#                         persist_directory=config.CHROMA_PERSIST_DIRECTORY
#                     )
#                     st.warning("Using mock LLM for demonstration. Install and run Ollama for full functionality.")
#                     logger.info("RAG pipeline initialized with mock LLM")
#                 except Exception as e2:
#                     st.error(f"Failed to initialize even with mock LLM: {str(e2)}")
#                     st.stop()

# def display_system_status():
#     """Display system status in sidebar"""
#     if 'rag_pipeline' in st.session_state:
#         with st.spinner("Getting system status..."):
#             status = st.session_state.rag_pipeline.get_system_status()

#         st.sidebar.subheader("🔧 System Status")

#         if status.get("status") == "operational":
#             st.sidebar.success("System Operational")

#             # Vector store info
#             vs_info = status.get("vector_store", {})
#             st.sidebar.write(f"**Vector Store:** {vs_info.get('store_type', 'Unknown')}")
#             st.sidebar.write(f"**Documents:** {vs_info.get('document_count', 0)}")

#             # LLM info
#             llm_info = status.get("llm_model", {})
#             model_name = llm_info.get("requested_model", "Unknown")
#             is_available = llm_info.get("is_available", False)
#             st.sidebar.write(f"**LLM Model:** {model_name}")
#             if is_available:
#                 st.sidebar.success("Model Available")
#             else:
#                 st.sidebar.warning("Model Not Available")

#             # Embedding model info
#             embed_info = status.get("embedding_model", {})
#             st.sidebar.write(f"**Embedding Model:** {embed_info.get('name', 'Unknown')}")
#             st.sidebar.write(f"**Embedding Dim:** {embed_info.get('dimension', 'Unknown')}")

#         else:
#             st.sidebar.error("System Error")
#             if "error" in status:
#                 st.sidebar.error(status["error"])

# def handle_pdf_upload():
#     """Handle PDF file upload and ingestion"""
#     st.subheader("Upload PDF Documents")

#     uploaded_files = st.file_uploader(
#         "Choose PDF files",
#         type="pdf",
#         accept_multiple_files=True,
#         help=f"Upload PDF files (max {config.MAX_FILE_SIZE_MB}MB each)"
#     )

#     if uploaded_files:
#         st.write(f"Selected {len(uploaded_files)} file(s)")

#         if st.button("Process PDFs", type="primary"):
#             progress_bar = st.progress(0)
#             status_text = st.empty()

#             success_count = 0
#             total_files = len(uploaded_files)

#             for i, uploaded_file in enumerate(uploaded_files):
#                 status_text.text(f"Processing {uploaded_file.name}...")

#                 # Check file size
#                 if uploaded_file.size > config.MAX_FILE_SIZE_MB * 1024 * 1024:
#                     st.warning(f"File {uploaded_file.name} is too large (>{config.MAX_FILE_SIZE_MB}MB)")
#                     continue

#                 # Save uploaded file temporarily
#                 with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
#                     tmp_file.write(uploaded_file.read())
#                     tmp_path = tmp_file.name

#                 try:
#                     # Process the PDF
#                     if st.session_state.rag_pipeline.ingest_single_pdf(tmp_path):
#                         success_count += 1
#                         st.success(f"Processed {uploaded_file.name}")
#                     else:
#                         st.error(f"Failed to process {uploaded_file.name}")

#                 except Exception as e:
#                     st.error(f"Error processing {uploaded_file.name}: {str(e)}")

#                 finally:
#                     # Clean up temporary file
#                     if os.path.exists(tmp_path):
#                         os.unlink(tmp_path)

#                 # Update progress
#                 progress_bar.progress((i + 1) / total_files)

#             status_text.text(f"Completed! Successfully processed {success_count}/{total_files} files.")

#             if success_count > 0:
#                 st.balloons()

# def handle_directory_upload():
#     """Handle directory-based PDF ingestion"""
#     st.subheader("Load PDFs from Directory")

#     pdf_dir = st.text_input(
#         "PDF Directory Path",
#         value=config.PDF_DATA_DIR,
#         help="Enter the path to directory containing PDF files"
#     )

#     if st.button("Load PDFs from Directory"):
#         if os.path.exists(pdf_dir):
#             with st.spinner("Processing PDFs from directory..."):
#                 try:
#                     success = st.session_state.rag_pipeline.ingest_pdfs_from_directory(pdf_dir)
#                     if success:
#                         st.success(f"Successfully processed PDFs from {pdf_dir}")
#                     else:
#                         st.warning("No PDFs found or processed")
#                 except Exception as e:
#                     st.error(f"Error processing directory: {str(e)}")
#         else:
#             st.error(f"Directory not found: {pdf_dir}")

# def handle_chat_interface():
#     """Handle the chat interface"""
#     st.subheader("Chat with Documents")

#     # Initialize chat history
#     if "messages" not in st.session_state:
#         st.session_state.messages = [
#             {"role": "assistant", "content": "Hello! I'm ready to answer questions about your uploaded documents. Upload some PDFs first, then ask me anything!"}
#         ]

#     # Display chat messages
#     for message in st.session_state.messages:
#         with st.chat_message(message["role"]):
#             st.markdown(message["content"])

#     # Chat input
#     if prompt := st.chat_input("Ask a question about your documents..."):
#         # Add user message to chat history
#         st.session_state.messages.append({"role": "user", "content": prompt})

#         # Display user message
#         with st.chat_message("user"):
#             st.markdown(prompt)

#         # Generate and display assistant response
#         with st.chat_message("assistant"):
#             with st.spinner("Thinking..."):
#                 try:
#                     # Get response from RAG pipeline
#                     result = st.session_state.rag_pipeline.query(prompt, return_sources=True)
#                     response = result["answer"]
#                     num_sources = result["num_sources"]

#                     # Display response
#                     st.markdown(response)

#                     # Display source information
#                     if num_sources > 0:
#                         with st.expander(f"Sources ({num_sources} documents found)"):
#                             if "sources" in result:
#                                 for i, source in enumerate(result["sources"], 1):
#                                     st.write(f"**Source {i}:** {source.get('metadata', {}).get('source', 'Unknown')}")
#                                     st.write(f"*Similarity:* {1 - source.get('distance', 1):.3f}")
#                                     with st.expander(f"Preview of Source {i}"):
#                                         st.write(source.get('content', '')[:300] + "...")
#                     else:
#                         st.info("This answer is based on general knowledge (no relevant documents found)")

#                 except Exception as e:
#                     response = f"Sorry, I encountered an error: {str(e)}"
#                     st.error(response)

#         # Add assistant response to chat history
#         st.session_state.messages.append({"role": "assistant", "content": response})

# def handle_settings():
#     """Handle application settings"""
#     st.sidebar.subheader("Settings")

#     # Clear chat history
#     if st.sidebar.button("Clear Chat History"):
#         st.session_state.messages = [
#             {"role": "assistant", "content": "Chat history cleared. How can I help you?"}
#         ]
#         st.rerun()

#     # Clear vector database
#     if st.sidebar.button("Clear All Documents", type="secondary"):
#         if st.sidebar.checkbox("I understand this will delete all documents"):
#             with st.spinner("Clearing vector database..."):
#                 try:
#                     if st.session_state.rag_pipeline.clear_vector_store():
#                         st.sidebar.success("Vector database cleared")
#                         st.rerun()
#                     else:
#                         st.sidebar.error("Failed to clear vector database")
#                 except Exception as e:
#                     st.sidebar.error(f"Error: {str(e)}")

#     # Advanced settings
#     with st.sidebar.expander("🔧 Advanced Settings"):
#         # Temperature setting
#         new_temp = st.slider("Temperature", 0.0, 1.0, config.TEMPERATURE, 0.1)

#         # Max retrieve docs
#         new_max_docs = st.slider("Max Retrieved Documents", 1, 10, config.MAX_RETRIEVE_DOCS)

#         if st.button("Apply Settings"):
#             # Update pipeline settings if needed
#             st.success("Settings would be applied here")

# def main():
#     """Main Streamlit application"""
#     # App header
#     st.title("Local RAG System")
#     st.markdown("Upload PDF documents and ask questions using local AI models")

#     # Initialize RAG pipeline
#     initialize_rag_pipeline()

#     # Display system status
#     display_system_status()

#     # Handle settings
#     handle_settings()

#     # Main interface tabs
#     tab1, tab2, tab3 = st.tabs(["💬 Chat", "📁 Upload Files", "📂 Load Directory"])

#     with tab1:
#         handle_chat_interface()

#     with tab2:
#         handle_pdf_upload()

#     with tab3:
#         handle_directory_upload()

#     # Footer
#     st.markdown("---")
#     st.markdown(
#         """
#         <div style='text-align: center; color: gray;'>
#         Local RAG System - Running entirely on your machine<br>
#         No data is sent to external servers
#         </div>
#         """,
#         unsafe_allow_html=True
#     )

# if __name__ == "__main__":
#     main()

"""
Streamlit web application for the RAG system with a bot-like interface.
"""
import streamlit as st
import os
import tempfile
import logging
from pathlib import Path
from typing import List
import time

# Import our RAG components
# Note: You will need to have your 'src' and 'config' files in the same directory.
# This example will use placeholder classes if they are not found.
try:
    from src.rag_pipeline import RAGPipeline
    import config
except ImportError:
    # Define dummy classes and config if the files are not available,
    # so the Streamlit app can still be previewed.
    class RAGPipeline:
        def __init__(self, *args, **kwargs):
            self.use_mock_llm = kwargs.get('use_mock_llm', False)
        def get_system_status(self):
            return {
                "status": "operational",
                "vector_store": {"store_type": "Chroma", "document_count": 0},
                "llm_model": {"requested_model": "mock-llm" if self.use_mock_llm else "gemma:2b", "is_available": True},
                "embedding_model": {"name": "all-MiniLM-L6-v2", "dimension": 384}
            }
        def ingest_single_pdf(self, path): return True
        def ingest_pdfs_from_directory(self, path): return True
        def query(self, text, return_sources=False):
            return {
                "answer": "This is a mock response. The RAG pipeline is not fully connected.",
                "num_sources": 0, "sources": []
            }
        def clear_vector_store(self): return True

    class Config:
        PAGE_TITLE = "Local RAG Bot"
        PAGE_ICON = "🤖"
        LAYOUT = "centered"
        VECTOR_STORE_TYPE = "Chroma"
        EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
        OLLAMA_LLM_MODEL = "gemma:2b"
        CHUNK_SIZE = 1000
        CHUNK_OVERLAP = 100
        MAX_RETRIEVE_DOCS = 4
        CHROMA_PERSIST_DIRECTORY = "db"
        TEMPERATURE = 0.1
        MAX_TOKENS = 512
        MAX_FILE_SIZE_MB = 25
        PDF_DATA_DIR = "data"
    config = Config()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Configure Streamlit page
st.set_page_config(
    page_title=config.PAGE_TITLE,
    page_icon=config.PAGE_ICON,
    layout=config.LAYOUT
)

def initialize_rag_pipeline():
    """Initialize RAG pipeline with configuration"""
    if 'rag_pipeline' not in st.session_state:
        with st.spinner("Initializing RAG system..."):
            try:
                st.session_state.rag_pipeline = RAGPipeline(
                    vector_store_type=config.VECTOR_STORE_TYPE,
                    embedding_model=config.EMBEDDING_MODEL_NAME,
                    llm_model=config.OLLAMA_LLM_MODEL,
                    chunk_size=config.CHUNK_SIZE,
                    chunk_overlap=config.CHUNK_OVERLAP,
                    max_retrieve_docs=config.MAX_RETRIEVE_DOCS,
                    use_mock_llm=False,
                    persist_directory=config.CHROMA_PERSIST_DIRECTORY,
                    temperature=config.TEMPERATURE,
                    max_tokens=config.MAX_TOKENS
                )
                st.toast("RAG system initialized successfully!", icon="✅")
                logger.info("RAG pipeline initialized in Streamlit session")
            except Exception as e:
                st.error(f"Failed to initialize RAG system: {str(e)}")
                st.info("Trying with mock LLM for demonstration...")
                try:
                    st.session_state.rag_pipeline = RAGPipeline(
                        vector_store_type=config.VECTOR_STORE_TYPE,
                        embedding_model=config.EMBEDDING_MODEL_NAME,
                        use_mock_llm=True,  # Use mock LLM as fallback
                        chunk_size=config.CHUNK_SIZE,
                        chunk_overlap=config.CHUNK_OVERLAP,
                        max_retrieve_docs=config.MAX_RETRIEVE_DOCS,
                        persist_directory=config.CHROMA_PERSIST_DIRECTORY
                    )
                    st.warning("Using mock LLM. Install and run Ollama for full functionality.")
                    logger.info("RAG pipeline initialized with mock LLM")
                except Exception as e2:
                    st.error(f"Failed to initialize even with mock LLM: {str(e2)}")
                    st.stop()

def display_system_status():
    """Display system status in the sidebar"""
    if 'rag_pipeline' in st.session_state:
        status = st.session_state.rag_pipeline.get_system_status()
        st.subheader("🔧 System Status")

        if status.get("status") == "operational":
            st.success("System Operational")
            vs_info = status.get("vector_store", {})
            st.write(f"**Vector Store:** {vs_info.get('store_type', 'N/A')} ({vs_info.get('document_count', 0)} docs)")

            llm_info = status.get("llm_model", {})
            model_name = llm_info.get("requested_model", "N/A")
            is_available = llm_info.get("is_available", False)
            st.write(f"**LLM Model:** {model_name} {'✅' if is_available else '⚠️'}")
        else:
            st.error("System Error")
            if "error" in status:
                st.error(status["error"])

def handle_pdf_upload():
    """Handle PDF file upload and ingestion in the sidebar"""
    uploaded_files = st.file_uploader(
        "Upload your PDF files here",
        type="pdf",
        accept_multiple_files=True,
        help=f"Upload PDF files (max {config.MAX_FILE_SIZE_MB}MB each)"
    )
    if uploaded_files:
        if st.button("Process Uploaded PDFs", type="primary", use_container_width=True):
            progress_bar = st.progress(0, "Starting PDF processing...")
            success_count = 0
            for i, uploaded_file in enumerate(uploaded_files):
                progress_text = f"Processing {uploaded_file.name}..."
                progress_bar.progress((i + 1) / len(uploaded_files), text=progress_text)

                if uploaded_file.size > config.MAX_FILE_SIZE_MB * 1024 * 1024:
                    st.warning(f"Skipped {uploaded_file.name} (>{config.MAX_FILE_SIZE_MB}MB)")
                    continue

                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.read())
                    tmp_path = tmp_file.name

                try:
                    if st.session_state.rag_pipeline.ingest_single_pdf(tmp_path):
                        success_count += 1
                except Exception as e:
                    st.error(f"Error with {uploaded_file.name}: {str(e)}")
                finally:
                    if os.path.exists(tmp_path):
                        os.unlink(tmp_path)
            
            progress_bar.progress(1.0, f"Completed! Processed {success_count}/{len(uploaded_files)} files.")
            if success_count > 0:
                st.balloons()

def handle_directory_upload():
    """Handle directory-based PDF ingestion in the sidebar"""
    pdf_dir = st.text_input(
        "Or, load PDFs from a local directory",
        value=config.PDF_DATA_DIR,
        help="Enter the path to a directory containing your PDF files"
    )
    if st.button("Load from Directory", use_container_width=True):
        if os.path.isdir(pdf_dir):
            with st.spinner("Processing directory..."):
                try:
                    st.session_state.rag_pipeline.ingest_pdfs_from_directory(pdf_dir)
                    st.success(f"Successfully processed PDFs from {pdf_dir}")
                except Exception as e:
                    st.error(f"Error processing directory: {str(e)}")
        else:
            st.error(f"Directory not found: {pdf_dir}")

def handle_chat_interface():
    """Handle the main chat interface"""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "assistant", "content": "Hello! I'm your document assistant. Upload some PDFs using the sidebar, then ask me anything about them!"}
        ]

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    result = st.session_state.rag_pipeline.query(prompt, return_sources=True)
                    response = result["answer"]
                    st.markdown(response)

                    if result.get("num_sources", 0) > 0 and "sources" in result:
                        with st.expander(f"Sources ({result['num_sources']} documents found)"):
                            for i, source in enumerate(result["sources"], 1):
                                st.write(f"**Source {i}:** {source.get('metadata', {}).get('source', 'Unknown')}")
                                st.write(f"*Similarity:* {1 - source.get('distance', 1):.3f}")
                                with st.expander(f"Preview"):
                                    st.write(source.get('content', '')[:300] + "...")
                except Exception as e:
                    response = f"Sorry, I encountered an error: {str(e)}"
                    st.error(response)
        
        st.session_state.messages.append({"role": "assistant", "content": response})

def handle_settings():
    """Handle application settings in the sidebar"""
    st.subheader("⚙️ Settings")

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.messages = [
            {"role": "assistant", "content": "Chat history cleared. How can I help?"}
        ]
        st.rerun()

    if st.button("⚠️ Clear All Documents", type="secondary", use_container_width=True):
        with st.spinner("Clearing vector database..."):
            try:
                st.session_state.rag_pipeline.clear_vector_store()
                st.success("Vector database cleared.")
                time.sleep(1)
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")

def main():
    """Main Streamlit application"""
    st.title(f"{config.PAGE_ICON} {config.PAGE_TITLE}")
    st.markdown("This bot allows you to chat with your documents using local AI models.")

    initialize_rag_pipeline()

    # --- Sidebar ---
    with st.sidebar:
        st.header("Controls")
        
        st.subheader("Add Documents")
        handle_pdf_upload()
        handle_directory_upload()
        
        st.markdown("---")
        display_system_status()
        
        st.markdown("---")
        handle_settings()

    # --- Main Chat Interface ---
    handle_chat_interface()

if __name__ == "__main__":
    main()
