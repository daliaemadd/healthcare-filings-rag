"""Settings. Override the model names and SEC contact in .env."""
import os
from pathlib import Path

from dotenv import find_dotenv, load_dotenv

load_dotenv(find_dotenv(usecwd=True))

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
FILINGS_DIR = DATA_DIR / "filings"
DB_DIR = DATA_DIR / "lancedb"

SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

# Where the models run. "onnx" and "none" let the app run without Ollama.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # ollama | anthropic | none
EMBED_PROVIDER = os.getenv("EMBED_PROVIDER", "ollama")  # ollama | onnx
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
# A compressed copy of nomic-embed-text, small enough for a free server.
ONNX_EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5"
ONNX_EMBED_REVISION = "e9b6763023c676ca8431644204f50c2b100d9aab"

# Limits for the public web app.
QUESTIONS_PER_HOUR = int(os.getenv("QUESTIONS_PER_HOUR", "30"))  # per visitor
MODEL_ANSWERS_PER_DAY = int(os.getenv("MODEL_ANSWERS_PER_DAY", "200"))  # everyone together
TRUST_PROXY = os.getenv("TRUST_PROXY", "0") == "1"  # read visitor IPs from the host's proxy
DEMO_DIR = Path(os.getenv("DEMO_DIR", "demo_data"))

# Retrieval versions. Set these in .env or per command to compare them.
CHUNKING = os.getenv("CHUNKING", "structured")  # fixed | structured
SEARCH_MODE = os.getenv("SEARCH_MODE", "hybrid")  # vector | keyword | hybrid
RERANK = os.getenv("RERANK", "blend")  # off | replace | blend
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L6-v2")

USE_FACTS = os.getenv("USE_FACTS", "1") == "1"  # answer standard figures from XBRL

CHUNK_CHARS = 1800  # fixed chunks
OVERLAP_CHARS = 200
STRUCTURED_CHARS = 1000
CANDIDATES = 30  # passages fused or reranked before keeping the top k
TOP_K = 5

NUM_CTX = 8192  # Ollama's context window, prompt and answer together
MAX_ANSWER_TOKENS = 700
