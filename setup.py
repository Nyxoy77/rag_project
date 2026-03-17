#!/usr/bin/env python3
"""
Setup script for Local RAG System
"""
import os
import subprocess
import sys
from pathlib import Path

def print_header(text):
    print("\n" + "="*60)
    print(f"{text}")
    print("="*60)

def check_python_version():
    """Check if Python version is compatible"""
    if sys.version_info < (3, 9):
        print("Python 3.9+ is required")
        return False
    print(f"Python {sys.version_info.major}.{sys.version_info.minor} detected")
    return True

def check_ollama():
    """Check if Ollama is available"""
    try:
        result = subprocess.run(['ollama', '--version'], 
                              capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print("Ollama is installed")
            return True
        else:
            print("Ollama is not working properly")
            return False
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
        print("Ollama is not installed or not in PATH")
        print("Install from: https://ollama.com")
        return False

def install_requirements():
    """Install Python requirements"""
    print("Installing Python dependencies...")
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        print("Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError:
        print("Failed to install dependencies")
        return False

def pull_ollama_models():
    """Pull required Ollama models"""
    models = [
        'llama3.2:3b',      
        'nomic-embed-text'   
    ]

    print("Pulling Ollama models...")

    for model in models:
        print(f"Downloading {model}...")
        try:
            subprocess.check_call(['ollama', 'pull', model])
            print(f"{model} downloaded successfully")
        except subprocess.CalledProcessError:
            print(f"Failed to download {model}")
            return False

    return True

def create_directories():
    """Create necessary directories"""
    directories = [
        'data/pdfs',
        'data/chroma_db',
        'data/faiss_index'
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {directory}")

def create_env_file():
    """Create .env file from template"""
    if not os.path.exists('.env'):
        if os.path.exists('.env.example'):
            import shutil
            shutil.copy('.env.example', '.env')
            print("Created .env file from template")
        else:
            print(".env.example not found, skipping .env creation")
    else:
        print(" .env file already exists")

def main():
    print_header("LOCAL RAG SYSTEM SETUP")

    # Check prerequisites
    print_header("CHECKING PREREQUISITES")
    if not check_python_version():
        return False

    if not check_ollama():
        print("\nSetup Instructions:")
        print("1. Install Ollama from https://ollama.com")
        print("2. Run 'ollama serve' to start the server")
        print("3. Run this setup script again")
        return False

    # Setup steps
    print_header("SETTING UP PROJECT")

    create_directories()
    create_env_file()

    if not install_requirements():
        return False

    if not pull_ollama_models():
        print("Model download failed. You can download them later with:")
        print("   ollama pull llama3.2:3b")
        print("   ollama pull nomic-embed-text")

    # Success message
    print_header("SETUP COMPLETE! 🎉")
    print("""
Local RAG System is ready to use!

Quick Start:
1. Place PDF files in: data/pdfs/
2. Run the application: streamlit run app.py
3. Open http://localhost:8501 in your browser

Documentation:
- Read README.md for detailed instructions
- Check config.py for configuration options

Troubleshooting:
- Ensure Ollama is running: ollama serve
- Check logs if issues occur
- Use mock mode for testing: set use_mock_llm=True in app.py

Happy RAG-ing! 
    """)

    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)