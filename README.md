# FinSight AI

FinSight AI is a question-answering app for financial documents. Ask in everyday language and it finds the passage that answers your question, shows the PDF page, and quotes the original wording. If the available documents cannot support an answer, FinSight says so.

I built FinSight around a problem I ran into with regulatory PDFs. Finding a relevant paragraph is only half the work. The answer also has to preserve details such as a deadline's starting point, an exception, or the edition of the circular being cited.

**Stack** · Python, FastAPI, Qdrant, Redis, Qwen, RoBERTa, Docker Compose

## What a question looks like

> Does a savings account stop earning interest when it becomes inoperative?

In the local historical corpus, FinSight retrieves the interest-payment clause from page 6 of the January 1, 2024 RBI circular. The response shows the excerpt and identifies the circular as marked withdrawn. You can ask the question without knowing the circular date or the formal wording.

## How it works

```mermaid
flowchart LR
    Q[Question] --> R[Hybrid retrieval]
    R --> S[Cross-encoder reranking]
    S --> V[Evidence verification]
    V --> A[Cited answer or abstention]
```

1. **Retrieve.** The app normalizes common abbreviations and typos, then combines dense and BM25 search in Qdrant. Dated questions can restrict retrieval to a specific circular.
2. **Rerank.** A cross-encoder compares the query with candidate passages. Yes-or-no questions also get a passage-level relevance check so closely related definitions rank below passages that address the specific fact.
3. **Verify.** RoBERTa extracts answer spans and Qwen checks whether the selected evidence answers the question. FastAPI returns a source and page only after verifying the quoted text against the authorized chunk. Redis handles rate limits and short-lived caching.

The tested local GPU setup uses 4-bit Qwen inference on an NVIDIA RTX 3050 Ti. The Docker Compose demo uses a small fictional corpus and runs without model downloads.

## What I tested

| Local regression check | Result |
| --- | --- |
| Answerable questions on three archived RBI circulars | 18/18 correct with citations checked against the PDFs |
| Unsupported questions in the original benchmark | 6/6 correctly withheld |
| Additional plain-language cases | 5/5 correct answers and 4/4 correct abstentions |
| Automated tests | 32 passed |
| P95 response time on the original 24 requests | 7.00 s |

The benchmark cases were available during development. These results describe the local historical corpus and the tested GPU setup. See the [evaluation notes](docs/evaluation.md) and [recorded metrics](benchmarks/results_summary.json).

## Run the demo

Start Docker Desktop, clone this repository, and open PowerShell in the project folder. Copy the example environment file and generate a local JWT secret.

```powershell
Copy-Item .env.example .env
python -c "import secrets; print(secrets.token_hex(32))"
```

Paste the generated value after `JWT_SECRET=` in `.env`. Leave demo mode enabled, then start the services and generate a bearer token.

```powershell
docker compose up --build -d --wait
docker compose exec -T api python -m app.token
```

Open [localhost:8000](http://127.0.0.1:8000), paste the token into the app, and ask **“What does PAY-404 indicate?”** You can also inspect the endpoints in the [local API docs](http://127.0.0.1:8000/docs).

```powershell
docker compose exec -T api python -m pytest -q
docker compose exec -T api python -m tests.smoke_live
```

## Use your own reviewed corpus

Place `indexed_chunks.jsonl`, `document_policy.json`, and `rag_config.json` in `data/`. Set `FINSIGHT_MODE=real` and `INSTALL_ML=1` in `.env`, then rebuild with Compose. The first real-mode start initializes model weights and builds the index from approved chunks. The [evaluation notes](docs/evaluation.md) explain the input records. The GPU overlay expects the locally built GPU base image and cached weights used in the validated laptop setup.

The archived RBI documents are useful for testing historical answers. Questions about current rules require current source material.
