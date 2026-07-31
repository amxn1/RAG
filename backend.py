import logging
from typing import Optional

logger = logging.getLogger(__name__)

class LLMBackend:
    """Base class for all LLM backends."""
    pass


class OllamaBackend(LLMBackend):
    """Ollama LLM backend"""

    def __init__(self, config, host: str = "http://localhost:11434", model: str = "llama3", **kwargs):
        self.config = config
        self.host = host or "http://localhost:11434"
        self.model = model or "llama3"
        self.client = None
        self._initialize_client()

    def _initialize_client(self):
        try:
            import ollama
            self.client = ollama.Client(host=self.host)
            try:
                models_resp = self.client.list()
                models_list = getattr(models_resp, 'models', [])
                avail_models = []
                for m in models_list:
                    if isinstance(m, dict):
                        avail_models.append(m.get('model', ''))
                    else:
                        avail_models.append(getattr(m, 'model', ''))

                # If requested model is 'llama3' but 'llama3:latest' is available in Ollama, adjust name
                if self.model not in avail_models:
                    if f"{self.model}:latest" in avail_models:
                        self.model = f"{self.model}:latest"
                    elif avail_models:
                        logger.info(f"Model '{self.model}' not exact match. Available models: {avail_models}")
            except Exception as e:
                logger.warning(f"Could not list Ollama models: {e}")
        except Exception as e:
            self.client = None
            logger.warning(f"Ollama client init failed: {e}")

    def generate(self, prompt: str, **kwargs) -> str:
        """Generate using Ollama"""
        if self.client is None:
            return "Error: Ollama not available. Ensure Ollama service is running and 'ollama' Python package is installed."
        options = {}
        if 'temperature' in kwargs and kwargs['temperature'] is not None:
            options['temperature'] = float(kwargs['temperature'])
        if 'top_p' in kwargs and kwargs['top_p'] is not None:
            options['top_p'] = float(kwargs['top_p'])
        if 'top_k' in kwargs and kwargs['top_k'] is not None:
            options['top_k'] = int(kwargs['top_k'])
        if 'max_new_tokens' in kwargs and kwargs['max_new_tokens'] is not None:
            options['num_predict'] = int(kwargs['max_new_tokens'])
        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                options=options
            )
            if isinstance(response, dict):
                return response.get('response', str(response))
            return getattr(response, 'response', str(response))
        except Exception as e:
            logger.error(f"Error generating with Ollama: {e}")
            return f"Error with Ollama model '{self.model}': {e}"

    def is_available(self) -> bool:
        """Check if Ollama client is available"""
        if self.client is None:
            return False
        try:
            self.client.list()
            return True
        except Exception:
            return False


def create_backend(backend_type: str, config, **kwargs):
    """Factory function to create a backend instance.
    Currently only supports 'ollama' backend.
    """
    if backend_type == "ollama":
        return OllamaBackend(config, **kwargs)
    else:
        # For backward compatibility, default to ollama
        # Log a warning if other types are requested
        if backend_type != "ollama":
            logger.warning(f"Backend type '{backend_type}' not supported. Falling back to 'ollama'.")
        return OllamaBackend(config, **kwargs)