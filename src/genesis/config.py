
import os

from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


# Locate the Genesis project root during development
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load environment variables
load_dotenv(PROJECT_ROOT / ".env")


def get_bool(name: str, default: bool) -> bool:

    value = os.getenv(name)

    if value is None:
        return default

    value = value.strip().lower()

    if value in {"true", "1", "yes", "on"}:
        return True

    if value in {"false", "0", "no", "off"}:
        return False

    raise ValueError(f"Invalid boolean value for {name}")


@dataclass(frozen=True)
class Settings:

    model_name: str = "qwen3:1.7b"

    ollama_host: str = "http://localhost:11434"

    thinking_enabled: bool = False

    keep_alive: str = "30m"

    context_window: int = 8192

    context_safety_margin: int = 128

    summary_max_tokens: int = 512
    
    summary_temperature: float = 0.0

    temperature: float = 0.7

    top_p: float = 0.9

    max_output_tokens: int = 2048

    system_prompt: str = (
        "You are Genesis, a private personal AI assistant. "
        "Provide accurate, concise and useful answers. "
        "Acknowledge uncertainty when appropriate."
    )

    def __post_init__(self):

        if not self.model_name.strip():
            raise ValueError("Model name cannot be empty.")

        if self.context_window <= 0:
            raise ValueError("Context window must be positive.")
        
        if self.summary_max_tokens <= 0:
            raise ValueError(
                "Summary token limit must be positive."
            )

        if not 0 <= self.summary_temperature <= 2:
            raise ValueError(
                "Summary temperature must be between 0 and 2."
            )

        if not 0 <= self.temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2.")

        if not 0 < self.top_p <= 1:
            raise ValueError("Top-p must be between 0 and 1.")

        if not 0 < self.max_output_tokens < self.context_window:
            raise ValueError(
                "Maximum output tokens must be positive "
                "and smaller than the context window."
            )
        
        if self.context_safety_margin < 0:
            raise ValueError(
                "Context safety margin cannot be negative."
            )

        if (self.max_output_tokens + self.context_safety_margin) >= self.context_window:
            raise ValueError(
                "Output reservation and safety margin must "
                "leave sufficient capacity for input."
            )


def load_settings() -> Settings:

    return Settings(
        model_name=os.getenv(
            "MODEL_NAME", "qwen3:1.7b"
        ),
        ollama_host=os.getenv(
            "OLLAMA_HOST", "http://localhost:11434"
        ),
        thinking_enabled=get_bool(
            "THINKING_ENABLED", False
        ),
        keep_alive=os.getenv(
            "KEEP_ALIVE", "30m"
        ),
        context_window=int(
            os.getenv("CONTEXT_WINDOW", "8192")
        ),
        summary_max_tokens=int(
            os.getenv("SUMMARY_MAX_TOKENS", "512")
        ),
        summary_temperature=float(
            os.getenv("SUMMARY_TEMPERATURE", "0.0")
        ),
        context_safety_margin=int(
            os.getenv("CONTEXT_SAFETY_MARGIN", "128")
        ),
        temperature=float(
            os.getenv("TEMPERATURE", "0.7")
        ),
        top_p=float(
            os.getenv("TOP_P", "0.9")
        ),
        max_output_tokens=int(
            os.getenv("MAX_OUTPUT_TOKENS", "2048")
        )
    )


settings = load_settings()
