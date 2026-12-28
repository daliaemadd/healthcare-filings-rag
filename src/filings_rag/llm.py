"""The only file that talks to a model. Swap providers here."""
from __future__ import annotations

from functools import lru_cache

import ollama

from . import config


def _explain(error: Exception) -> SystemExit:
    if isinstance(error, ollama.ResponseError):
        return SystemExit(
            f"Ollama error: {error.error}\n"
            f"If a model is missing, run: ollama pull {config.LLM_MODEL} "
            f"and ollama pull {config.EMBED_MODEL}"
        )
    return SystemExit("Can't reach Ollama. Open the Ollama app and try again.")


@lru_cache(maxsize=1)
def _onnx_embedder():
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    def fetch(name: str) -> str:
        return hf_hub_download(
            config.ONNX_EMBED_MODEL, name, revision=config.ONNX_EMBED_REVISION
        )

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    options.enable_cpu_mem_arena = False  # keeps memory low
    # Optimizing the model on every start takes longer than it saves here.
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    model = onnxruntime.InferenceSession(
        fetch("onnx/model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return Tokenizer.from_file(fetch("tokenizer.json")), model


def _embed_onnx(text: str) -> list[float]:
    import numpy as np

    tokenizer, model = _onnx_embedder()
    ids = np.array([tokenizer.encode(text).ids[:2048]], dtype=np.int64)
    tokens = model.run(
        None,
        {
            "input_ids": ids,
            "token_type_ids": np.zeros_like(ids),
            "attention_mask": np.ones_like(ids),
        },
    )[0][0]
    vector = tokens.mean(axis=0)
    return (vector / np.linalg.norm(vector)).tolist()


def _embed(texts: list[str], prefix: str) -> list[list[float]]:
    if config.EMBED_PROVIDER == "onnx":
        return [_embed_onnx(prefix + text) for text in texts]
    # nomic-embed-text is trained with these prefixes; other models may not be.
    if config.EMBED_MODEL.startswith("nomic"):
        texts = [prefix + t for t in texts]
    try:
        # truncate=False: fail loudly rather than silently cut long text.
        response = ollama.embed(model=config.EMBED_MODEL, input=texts, truncate=False)
    except (ollama.ResponseError, ConnectionError) as error:
        raise _explain(error) from error
    return [list(vector) for vector in response["embeddings"]]


def embed_documents(texts: list[str]) -> list[list[float]]:
    return _embed(texts, "search_document: ")


def embed_query(text: str) -> list[float]:
    return _embed([text], "search_query: ")[0]


def generate(system: str, prompt: str) -> str:
    if config.LLM_PROVIDER == "anthropic":
        return _generate_anthropic(system, prompt)
    if config.LLM_PROVIDER != "ollama":
        raise SystemExit(f"Can't generate with LLM_PROVIDER: {config.LLM_PROVIDER!r}")
    return _generate_ollama(system, prompt)


@lru_cache(maxsize=1)
def _anthropic_client():
    import anthropic

    return anthropic.Anthropic(timeout=60.0)  # reads ANTHROPIC_API_KEY


def _generate_anthropic(system: str, prompt: str) -> str:
    import anthropic

    try:
        response = _anthropic_client().messages.create(
            model=config.ANTHROPIC_MODEL,
            max_tokens=2000,  # room for brief thinking as well as the answer
            output_config={"effort": "low"},
            system=system,
            messages=[{"role": "user", "content": prompt}],
        )
    except anthropic.AuthenticationError as error:
        raise SystemExit("The Claude API key is missing or invalid.") from error
    except anthropic.RateLimitError as error:
        raise SystemExit("The Claude API is rate limited. Try again shortly.") from error
    except anthropic.APIStatusError as error:
        raise SystemExit(f"Claude API error {error.status_code}: {error.message}") from error
    except anthropic.APIConnectionError as error:
        raise SystemExit("Can't reach the Claude API.") from error
    text = "".join(block.text for block in response.content if block.type == "text").strip()
    if response.stop_reason == "refusal" or not text:
        raise SystemExit(f"The model gave no answer (stop reason: {response.stop_reason}).")
    return text


def _generate_ollama(system: str, prompt: str) -> str:
    # Rough, cautious estimate: tables use about 2.5 characters per token.
    estimated = (len(system) + len(prompt)) / 2.5
    if estimated > config.NUM_CTX - config.MAX_ANSWER_TOKENS:
        raise ValueError("Prompt may not fit in NUM_CTX; send fewer or shorter chunks")
    try:
        response = ollama.chat(
            model=config.LLM_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            options={
                "temperature": 0,
                "num_ctx": config.NUM_CTX,
                "num_predict": config.MAX_ANSWER_TOKENS,
            },
        )
    except (ollama.ResponseError, ConnectionError) as error:
        raise _explain(error) from error
    return response["message"]["content"].strip()
