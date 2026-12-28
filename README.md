# Healthcare Filings RAG

**[Try the live app](https://healthcare-filings-rag.onrender.com)** (it sleeps when idle, so the first visit can take a minute or two)

Ask questions about healthcare companies' SEC filings and check every answer against its source. Runs entirely on your own machine, with a lighter version for free hosting.

## How it works

```
EDGAR 10-K -> clean text -> chunks by heading and table -> embeddings -> LanceDB
standard figure? -> SEC structured data (XBRL) -> math in code -> cited answer
otherwise        -> vector + keyword search -> reranker vote -> top 5 chunks -> local LLM -> cited answer -> citation checks
```

## Setup

Needs Python 3.11+ and [Ollama](https://ollama.com).

```bash
python3.15 -m venv .venv && source .venv/bin/activate && pip install -e ".[dev]"
ollama pull llama3.2:3b && ollama pull nomic-embed-text
cp .env.example .env   # then set SEC_USER_AGENT to your name and email
```

## Use

```bash
filings download UNH --year 2024
filings index
filings search "medical care ratio" --ticker UNH
filings ask "What were total revenues for 2024?" --ticker UNH
```

Or use the web app at http://localhost:8000, which shows the cited passage beside each answer and links to that spot in the SEC filing:

```bash
filings serve
```

The API is documented at `/docs`. Run tests with `pytest`. They don't need Ollama or a network connection. The first search downloads a small reranker (about 90 MB).

## Results

Run with `llama3.2:3b` and `nomic-embed-text` on an 8 GB M3 MacBook Pro, except the hosted version.

**Search, one change at a time** (recall@5: the right passage is in the top 5)

| Version | Settings | 85-question set | 20 held-out questions |
|---|---|---|---|
| Baseline: fixed-size chunks, vector search | `fixed` `vector` `off` | 54.3% | 75% |
| + Chunks that follow headings and tables | `structured` `vector` `off` | 80.0% | 85% |
| + Keyword search (hybrid) | `structured` `hybrid` `off` | 88.6% | 85% |
| Reranker decides the final order | `structured` `hybrid` `replace` | 87.1% | not run |
| **Reranker gets one vote (current)** | `structured` `hybrid` `blend` | **91.4%** | 85% |

**Full answers** (share of answerable questions answered correctly)

| Version | 85-question set | 20 held-out questions | 33 number questions |
|---|---|---|---|
| Baseline | 52.9% | 65% | not run |
| + Better search | 87.1% | 75% | 51.6% |
| **+ Exact figures from XBRL (current)** | **92.9%** | **85%** | **83.9%** |
| Hosted version: lighter search, Claude Haiku 5.5 | 94.3% | 90% | 90.3% |

Every unanswerable question was correctly declined in every run. All 50 answers that came from XBRL across the three sets were correct, each in under 0.3 seconds. In the current version, 80.4% of the search-based answers on the main set cite a passage containing the answer (93.2% in the hosted version).

In the hosted version, every answerable question whose source passage was found was answered correctly. All 9 misses across the three sets were questions where search missed the passage. It declined most of those, but once gave a wrong figure without a warning (UnitedHealth's cash income taxes).

**What I learned**

- Chunking mattered most. The baseline cut tables away from their column headers and titles.
- A general-purpose reranker found better sentences but pushed tables of figures down, so replacing the search order with its order did not help. Giving it one vote did on the main set, by 2 questions, but not on the held-out set. `RERANK=off` is a reasonable, lighter choice.
- A small model is unreliable at picking a figure out of a large table and at arithmetic. Looking figures up and calculating in code fixed that for standard measures.
- The search improvements were designed after reading the main set's failures, so the held-out questions are the fairer test. With only 20, each is worth 5 points.

## Hosted demo

The Docker image leaves out PyTorch and Ollama so it can run on a free server with 512 MB of memory:

- Embeddings use a compressed ONNX copy of the same model. The reranker is off. Recall@5 is 88.6% on the main set and 85% on the held-out set, the same as the full version without its reranker.
- By default the image has no LLM. Standard figures get exact answers, example questions show saved answers, and other questions show the closest passages.
- Set `LLM_PROVIDER=anthropic` and `ANTHROPIC_API_KEY` for written answers. These use Claude Haiku 5.5. The 88 written answers in the benchmark cost about 2 cents in total. `render.yaml` turns this on and Render asks for the key.
- Limits: 30 questions an hour per visitor and 200 model answers a day in total (`QUESTIONS_PER_HOUR`, `MODEL_ANSWERS_PER_DAY`). The counts reset when the app restarts, so also set a spend limit with the API provider.

```bash
docker build -t filings-demo . && docker run -p 7860:7860 filings-demo
```

To publish it, push this repo to GitHub, then in [Render](https://render.com) choose New > Blueprint and pick the repo. Render reads `render.yaml`. Free apps sleep after 15 minutes without visitors, so the first visit can take a minute or two.

After adding filings, refresh the bundled data with `filings export` and `python scripts/make_examples.py`.

## Exact figures

Companies file their main figures with the SEC in a structured format called XBRL. For about 20 standard company-wide measures, such as revenue, net income and long-term debt, the app looks the figure up and does any math (changes, percentages, ratios) in code. The LLM isn't involved.

It only does this when it understands every word of the question. A product, segment, unknown company or "why" sends the question to search, as does a figure the company doesn't report under a standard name. `eval/numbers.jsonl` includes 11 trap questions for this, such as "What were Optum Rx's revenues?", and all 11 went to search. All 227 figures available for the five filings were checked against the filing text.

"Net income" means the amount attributable to the company's shareholders, and answers say so.

## Evaluation

`eval/questions.jsonl` has 85 questions, 17 for each of five companies' 2024 10-Ks (UNH, CVS, PFE, LLY, HCA):

| Type | Count | Example |
|---|---|---|
| Lookup | 35 | What was CVS Health's operating income in 2024? |
| Comparison | 20 | How did Pfizer's cost of sales change from 2023 to 2024? |
| Explanation | 15 | Why did Trulicity revenue fall in the U.S. in 2024? |
| Unanswerable | 15 | How many Medicare Advantage members does Humana have? |

Every answerable question has at least one exact quote from its filing. The script checks that each quote is still there before scoring.

```bash
for t in UNH CVS PFE LLY HCA; do filings download $t --year 2024; done
filings index
filings eval my-change --retrieval-only   # seconds: search quality only
filings eval my-change                    # minutes: full answers from the LLM
```

To compare versions, set `CHUNKING`, `SEARCH_MODE`, `RERANK` and `USE_FACTS` (see `.env.example`). Each chunking version has its own index:

```bash
CHUNKING=fixed filings index
CHUNKING=fixed SEARCH_MODE=vector RERANK=off filings eval my-baseline --retrieval-only
filings eval my-holdout --questions eval/holdout.jsonl
filings eval my-numbers --questions eval/numbers.jsonl
```

Each run is saved to `eval/results/<label>.json` with every answer, so failures can be read one by one.

**How scoring works**

- **Recall@5:** a top-5 passage contains a known source quote.
- **Answer accuracy:** the answer contains the expected figures. For "why" questions it must contain enough key terms, which is approximate.
- **Citation correct:** among answers given, a cited passage contains a known source quote.
- **Correct refusals:** unanswerable questions the system declined to answer.

Each question is searched only within its own company's filing.

## Known limitations

- Search still misses some rows deep inside large tables.
- For figures outside the standard list, such as product sales, the model can still pick the wrong number from a table, and the checks rarely flag it.
- Unusual wording of a standard figure falls back to search, which is less accurate.
- Questions cover one fiscal year and were drafted with AI help, then checked in code against the filings.
- The checks catch invented citations and figures. They don't prove that a passage supports the claim citing it.

Not investment advice.
