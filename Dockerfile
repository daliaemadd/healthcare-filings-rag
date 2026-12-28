# 3.13 because onnxruntime has no Python 3.15 release yet.
FROM python:3.13-slim

RUN useradd --create-home --uid 1000 app
WORKDIR /app
RUN chown app:app /app
USER app
ENV PATH=/home/app/.local/bin:$PATH PYTHONUNBUFFERED=1

COPY --chown=app requirements-demo.txt ./
RUN pip install --user --no-cache-dir -r requirements-demo.txt
COPY --chown=app pyproject.toml README.md ./
COPY --chown=app src ./src
RUN pip install --user --no-cache-dir --no-deps .

# RERANK=off because the reranker is too heavy for a free server.
# LLM_PROVIDER=none costs nothing. Set it to "anthropic" and add ANTHROPIC_API_KEY for written answers.
ENV EMBED_PROVIDER=onnx RERANK=off LLM_PROVIDER=none TRUST_PROXY=1
# Include the search model, so the app starts without downloading it.
RUN python -c "from filings_rag import llm; llm.embed_query('warm up')"
ENV HF_HUB_OFFLINE=1
# Many threads on a fraction of a CPU made the first search take two minutes.
ENV LANCE_CPU_THREADS=1 LANCE_IO_THREADS=1 TOKIO_WORKER_THREADS=1 RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1

COPY --chown=app demo_data ./demo_data
RUN filings import

EXPOSE 7860
CMD ["sh", "-c", "exec filings serve --host 0.0.0.0 --port ${PORT:-7860}"]
