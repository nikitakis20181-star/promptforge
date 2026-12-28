# PromptForge — AI Prompt Optimizer

[Русский](README.md) · **English**

Describe a task. PromptForge generates up to 100 prompt variants, tests them, improves the
best ones with a genetic algorithm and returns the top 3 with metrics. The finalists are
A/B tested against your baseline on test cases that were not used to select them
(paired bootstrap, 95% interval).

## Quick start

Requires Python 3.11+.

```bash
git clone https://github.com/YOUR_USERNAME/promptforge.git
cd promptforge
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
promptforge create-key --email you@example.com --plan team
uvicorn promptforge.api:app
```

Open http://localhost:8000 and paste the key. API reference: `/docs`.
The web UI is in Russian.

The default **demo mode** (`mock`) simulates answers and scores, so it says nothing about
prompt quality. To use a real model, set the variables listed in `.env.example`.

**Cost:** one run makes up to `max_calls` paid requests (1500 by default).

## Status

MVP: single process, SQLite, no rate limiting. Not tested against real models, real Stripe
or a production load. See the limitations in the [Russian README](README.md#ограничения-mvp).

## License

[MIT](LICENSE)
