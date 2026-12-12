# FinSight AI

I built FinSight to make it easier to look up answers in RBI circulars. Ask a question in plain English and the app shows the answer with a quote and page number. If it can't find enough evidence, it says so.

Built with Python, FastAPI, Qdrant, Redis, Qwen, and Docker.

## Results

I tested it on three archived RBI circulars. It answered all 18 supported questions with verified PDF citations and withheld answers on all six unsupported questions. [Evaluation notes](evaluation/evaluation.md)

## Run locally

Start Docker Desktop. Copy `deployment/.env.example` to `.env` and set `JWT_SECRET` to a random value of at least 32 characters. Then run:

```powershell
docker compose up --build -d --wait
docker compose exec -T api python -m app.token
```

Open [localhost:8000](http://127.0.0.1:8000), paste the token, and ask *“What does PAY-404 indicate?”* The demo uses fictional data.
