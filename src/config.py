"""Configuration management for the stocks trading agent.

Loads environment variables from .env file and provides typed access
to all configuration values used across the codebase.
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load .env from project root
_project_root = Path(__file__).parent.parent
load_dotenv(_project_root / ".env", override=True)


class GroqConfig(BaseModel):
    """Groq LLM API configuration."""

    api_key: str = Field(default="", description="Groq API key")
    model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model to use for text analysis",
    )


class LlamaCppConfig(BaseModel):
    """Local llama-cpp server configuration (OpenAI-compatible endpoint)."""

    base_url: str = Field(
        default="http://localhost:8081/v1",
        description="Base URL of the llama-cpp OpenAI-compatible server",
    )
    model: str = Field(
        default="/Users/sully/models/qwen2.5-7b/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        description="GGUF model path for the local llama-cpp server",
    )
    api_key: str = Field(
        default="no-key-required",
        description="API key for the local server (often just a placeholder)",
    )


class EdgarConfig(BaseModel):
    """SEC EDGAR API configuration."""

    user_email: str = Field(
        default="",
        description="EDGAR user email (required by SEC for API identification)",
    )


class DatabaseConfig(BaseModel):
    """Database configuration."""

    chroma_path: str = Field(
        default="data/chroma",
        description="Path to ChromaDB persistent storage",
    )
    sqlite_path: str = Field(
        default="data/stocks.db",
        description="Path to SQLite database",
    )


class FinnhubConfig(BaseModel):
    """Finnhub API configuration for company/market news."""

    api_key: str = Field(
        default="",
        description="Finnhub API key (get one at finnhub.io)",
    )


class Settings(BaseModel):
    """Application settings loaded from environment variables."""

    groq: GroqConfig = Field(default_factory=GroqConfig)
    llama_cpp: LlamaCppConfig = Field(default_factory=LlamaCppConfig)
    edgar: EdgarConfig = Field(default_factory=EdgarConfig)
    database: DatabaseConfig = Field(default_factory=DatabaseConfig)
    finnhub: FinnhubConfig = Field(default_factory=FinnhubConfig)

    @classmethod
    def from_env(cls) -> "Settings":
        """Load settings from environment variables.

        Returns:
            Settings instance populated from .env file
        """
        return cls(
            groq=GroqConfig(
                api_key=os.environ.get("GROQ_API_KEY", ""),
                model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"),
            ),
            llama_cpp=LlamaCppConfig(
                base_url=os.environ.get("LLAMA_CPP_BASE_URL", "http://localhost:8080/v1"),
                api_key=os.environ.get("LLAMA_CPP_API_KEY", "no-key-required"),
                model=os.environ.get("LLAMA_CPP_MODEL", "/Users/sully/models/qwen2.5-3b/qwen2.5-3b-instruct-q4_k_m.gguf"),
            ),
            edgar=EdgarConfig(
                user_email=os.environ.get("EDGAR_USER", ""),
            ),
            database=DatabaseConfig(
                chroma_path=os.environ.get("CHROMA_PATH", "data/chroma"),
                sqlite_path=os.environ.get("SQLITE_PATH", "data/stocks.db"),
            ),
            finnhub=FinnhubConfig(
                api_key=os.environ.get("FINNHUB_API_KEY", ""),
            ),
        )


# Singleton settings instance
settings = Settings.from_env()
