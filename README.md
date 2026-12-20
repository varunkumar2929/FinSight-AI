# FinSight AI

FinSight is a question-answering app for financial documents. I built it to make RBI circulars easier to search when you know the question but may not know the circular date, section, or exact wording. Each supported answer comes with a quote and page number so you can check it yourself.

## Example

> Does a savings account stop earning interest when it becomes inoperative?

FinSight finds the interest-payment clause on page 6 of the January 1, 2024 RBI circular. It quotes the relevant passage and flags that the circular is marked withdrawn. This is an example of how the app answers questions about a specific document.

## How it works

1. **Find relevant passages.** FinSight normalizes common typos and shorthand, then combines semantic search with BM25 keyword search in Qdrant.
2. **Rank the evidence.** A cross-encoder compares the question against the retrieved passages. RoBERTa extracts candidate answer spans, and Qwen checks whether the evidence addresses the question.
3. **Return an answer with a citation.** FastAPI checks that the quote appears in an authorized source passage. If the evidence is insufficient, the app withholds the answer. Redis handles rate limiting and short-lived caching.

The app runs through Docker Compose. I tested its real-data mode with a 4-bit Qwen model on an RTX 3050 Ti.

## Evaluation

The local regression tests used three archived RBI circulars.

| Test | Result |
| --- | --- |
| Answerable questions | 18/18 correct, with citations checked against the PDFs |
| Unsupported questions | 6/6 correctly withheld |
| Additional plain-language cases | 5 correct answers and 4 correct abstentions |
| Automated tests | 32 passed |

These are results on the project’s regression suite. The [evaluation notes](evaluation/evaluation.md) describe the corpus and test setup. The [results summary](evaluation/results_summary.json) includes latency and source metadata.

## Run the demo locally

Start Docker Desktop. Clone the repo and run the following in PowerShell from the repo root.

```powershell
Copy-Item deployment/.env.example .env
python -c "import secrets; print(secrets.token_hex(32))"
```

Paste the generated value after `JWT_SECRET=` in `.env`, then start the services and generate a token.

```powershell
docker compose up --build -d --wait
docker compose exec -T api python -m app.token
```

Open [localhost:8000](http://127.0.0.1:8000), paste the token, and try **“What does PAY-404 indicate?”** The default demo uses fictional data and requires no model downloads. There’s also a [local API reference](http://127.0.0.1:8000/docs).

## Use a reviewed document set

Create a `data/` folder and add `indexed_chunks.jsonl`, `document_policy.json`, and `rag_config.json` from a reviewed corpus export. Set `FINSIGHT_MODE=real` and `INSTALL_ML=1` in `.env`, then rebuild with Docker Compose. The first real-mode run loads the model weights and builds the search index from approved passages. See the [corpus notes](evaluation/evaluation.md) for the required fields.

The code is in [`app/`](app/), the experiment notebooks are in [`notebooks/`](notebooks/), and the Docker configuration is in [`deployment/`](deployment/).


## Open-source project

FinSight AI is released under the [Apache License 2.0](LICENSE). Contributions are welcome; please read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

- [Report a bug](https://github.com/varunkumar2929/FinSight-AI/issues/new?template=bug_report.md)
- [Request a feature](https://github.com/varunkumar2929/FinSight-AI/issues/new?template=feature_request.md)
- [Security policy](SECURITY.md)

Please use synthetic or public data in issues and pull requests. Do not post private financial records, credentials, API keys, or confidential documents.

## Project status and limitations

FinSight is an independently maintained project in active early development. The published evaluation numbers describe the documented local regression corpus only; they are not claims of production accuracy, independent validation, or current regulatory advice. The archived RBI circulars include documents marked withdrawn. Always consult the latest official source and qualified professionals for current regulatory decisions.

External contributions, usage and adoption will be reported only when they can be verified.
