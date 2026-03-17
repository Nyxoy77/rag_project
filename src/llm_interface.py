"""
LLM interface for interacting with Ollama models (STRICT GROUNDING)
"""
import logging
from typing import List, Dict, Any, Optional, Iterator

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class OllamaLLMInterface:
    """Interface for interacting with Ollama LLM models with strict grounding"""

    def __init__(
        self,
        model_name: str = "llama3.2:3b",
        base_url: str = "http://localhost:11434",
        temperature: float = 0.1,
        max_tokens: int = 250  # shorter for faster, focused answers
    ):
        self.model_name = model_name
        self.base_url = base_url
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = None
        self._initialize_client()

    def _initialize_client(self):
        """Initialize Ollama client"""
        try:
            import ollama
            self.client = ollama.Client(host=self.base_url)
            # Test connection
            self._test_connection()
            logger.info(f"Ollama client initialized with model: {self.model_name}")
        except ImportError:
            logger.error("Ollama package not found. Install with: pip install ollama")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Ollama client: {str(e)}")
            raise

    def _parse_available_models(self, models_payload: Dict[str, Any]) -> List[str]:
        """
        Robustly parse available model names/tags from /api/tags or client.list()
        Supports possible keys: 'models', 'tags' and fields 'name', 'model', 'tag'.
        """
        seq = models_payload.get("models") or models_payload.get("tags") or []
        available = []
        for m in seq:
            if isinstance(m, dict):
                name = m.get("name") or m.get("model") or m.get("tag")
                if name:
                    available.append(name)
            elif isinstance(m, str):
                available.append(m)
        if not available:
            logger.warning(f"Unrecognized models payload structure: {models_payload}")
        return available

    def _test_connection(self):
        """Test connection to Ollama server"""
        try:
            models = self.client.list()
            available_models = self._parse_available_models(models)
            if self.model_name not in available_models:
                logger.warning(f"Model {self.model_name} not found in available models: {available_models}")
                logger.info(f"You can pull the model with: ollama pull {self.model_name}")
            else:
                logger.info(f"Model {self.model_name} is available")
        except Exception as e:
            logger.error(f"Failed to connect to Ollama server: {str(e)}")
            raise

    def _strict_system_message(self) -> str:
        """
        Strict grounding instruction:
        - Only use provided context
        - Abstain with a fixed phrase when answer not present
        - Keep answers short
        """
        return (
            "Use only the provided context to answer the question. "
            "If the answer is not explicitly present in the context, reply exactly: "
            "\"Not found in the documents.\" "
            "Do not use general knowledge or external information. "
            "Keep the answer concise (2-4 sentences)."
        )

    def generate_response(self, prompt: str, system_message: Optional[str] = None) -> str:
        """Generate response from the LLM"""
        try:
            messages = []
            # Add system message (strict grounding by default)
            if system_message:
                messages.append({"role": "system", "content": system_message})
            else:
                messages.append({"role": "system", "content": self._strict_system_message()})

            # Add user prompt
            messages.append({"role": "user", "content": prompt})

            # Generate response
            response = self.client.chat(
                model=self.model_name,
                messages=messages,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            )
            return response["message"]["content"]
        except Exception as e:
            logger.error(f"Failed to generate response: {str(e)}")
            raise

    def generate_response_with_context(
        self,
        query: str,
        context_documents: List[Dict[str, Any]],
        system_message: Optional[str] = None
    ) -> str:
        """
        Generate response using provided context documents with strict grounding.
        If no context is available, we instruct the model to abstain.
        """
        try:
            context_text = self._build_context(context_documents, max_length=2500)

            if context_text:
                prompt = f"""Context (verbatim excerpts from the uploaded documents):
{context_text}

Question: {query}

Answer ONLY using the context above. If the answer is not explicitly present, reply exactly: "Not found in the documents."
Respond in 2-4 concise sentences."""
            else:
                # Force abstention in the no-context case
                prompt = f"""No context is available.

Question: {query}

Reply exactly: "Not found in the documents." Do not use general knowledge."""

            return self.generate_response(prompt, system_message)

        except Exception as e:
            logger.error(f"Failed to generate response with context: {str(e)}")
            raise

    def stream_response(self, prompt: str, system_message: Optional[str] = None) -> Iterator[str]:
        """Generate streaming response from the LLM (still strict-grounded)"""
        try:
            messages = []
            if system_message:
                messages.append({"role": "system", "content": system_message})
            else:
                messages.append({"role": "system", "content": self._strict_system_message()})
            messages.append({"role": "user", "content": prompt})

            stream = self.client.chat(
                model=self.model_name,
                messages=messages,
                stream=True,
                options={
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens
                }
            )

            for chunk in stream:
                if "message" in chunk and "content" in chunk["message"]:
                    yield chunk["message"]["content"]

        except Exception as e:
            logger.error(f"Failed to generate streaming response: {str(e)}")
            raise

    def _build_context(self, documents: List[Dict[str, Any]], max_length: int = 2500) -> str:
        """Build context string from retrieved documents (shorter for faster inference)"""
        if not documents:
            return ""
        parts, size = [], 0
        for i, doc in enumerate(documents, 1):
            content = doc.get("content", "")
            source = doc.get("metadata", {}).get("source", "Unknown")
            chunk = f"Document {i} (Source: {source}):\n{content}\n"
            if size + len(chunk) > max_length:
                break
            parts.append(chunk)
            size += len(chunk)
        return "\n".join(parts)

    def check_model_availability(self) -> Dict[str, Any]:
        """Check if the specified model is available"""
        try:
            models = self.client.list()
            available_models = self._parse_available_models(models)
            return {
                "requested_model": self.model_name,
                "is_available": self.model_name in available_models,
                "available_models": available_models
            }
        except Exception as e:
            logger.error(f"Failed to check model availability: {str(e)}")
            return {
                "requested_model": self.model_name,
                "is_available": False,
                "error": str(e)
            }

    def pull_model(self) -> bool:
        """Pull the model if it's not available"""
        try:
            logger.info(f"Pulling model: {self.model_name}")
            self.client.pull(self.model_name)
            logger.info(f"Successfully pulled model: {self.model_name}")
            return True
        except Exception as e:
            logger.error(f"Failed to pull model {self.model_name}: {str(e)}")
            return False

    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the current model"""
        try:
            model_info = self.client.show(self.model_name)
            return {"name": self.model_name, "details": model_info}
        except Exception as e:
            logger.error(f"Failed to get model info: {str(e)}")
            return {"name": self.model_name, "error": str(e)}


class MockLLMInterface:
    """Mock LLM interface for testing without Ollama (accepts **kwargs for flexibility)"""

    def __init__(self, model_name: str = "mock-llm", **kwargs):
        self.model_name = model_name
        logger.info(f"Mock LLM initialized: {model_name}")

    def generate_response(self, prompt: str, system_message: Optional[str] = None) -> str:
        """Generate mock response"""
        return f"This is a mock response to: {prompt[:100]}..."

    def generate_response_with_context(
        self,
        query: str,
        context_documents: List[Dict[str, Any]],
        system_message: Optional[str] = None
    ) -> str:
        """Generate mock response with context"""
        context_count = len(context_documents)
        if context_count == 0:
            return "Not found in the documents."
        return f"Based on {context_count} context documents, here's a mock response to: {query}"

    def stream_response(self, prompt: str, system_message: Optional[str] = None) -> Iterator[str]:
        """Generate mock streaming response"""
        response = f"Mock streaming response to: {prompt}"
        for word in response.split():
            yield word + " "

    def check_model_availability(self) -> Dict[str, Any]:
        """Mock model availability check"""
        return {
            "requested_model": self.model_name,
            "is_available": True,
            "available_models": [self.model_name]
        }


def create_llm_interface(use_mock: bool = False, **kwargs) -> object:
    """Factory function to create LLM interface"""
    if use_mock:
        return MockLLMInterface(**kwargs)
    else:
        return OllamaLLMInterface(**kwargs)


if __name__ == "__main__":
    # Basic self-test
    print("Testing LLM Interface...")
    try:
        llm = create_llm_interface(use_mock=False)
        availability = llm.check_model_availability()
        print(f"Model availability: {availability}")
        if availability.get("is_available", False):
            response = llm.generate_response("Say hello in one short sentence.")
            print(f"Response: {response[:200]}...")
        else:
            print("Model not available, using mock interface...")
            llm = create_llm_interface(use_mock=True)
            response = llm.generate_response("Say hello.")
            print(f"Mock response: {response}")
        print("LLM interface test completed")
    except Exception as e:
        print(f"LLM interface test failed: {e}")
        print("Using mock interface instead...")
        llm = create_llm_interface(use_mock=True)
        response = llm.generate_response("Test query")
        print(f"Mock response: {response}")
