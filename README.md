# AI Threat Detection

A proof of concept in which an LLM reads security log lines, labels each one as benign, suspicious or malicious, and explains why.

```text
2024-01-15 10:30:22 ERROR user=unknown action=sql_query query="SELECT * FROM users WHERE '1'='1'" status=blocked
→ malicious: SQL injection pattern in query
```

That label comes from the offline mode described below.

## How it works

```text
Streamlit UI ──► ThreatDetectionAgent ──► LLMClient ──► Hugging Face model (live mode)
                        │                         └───► pattern rules      (offline mode)
                        └──► CSV storage ──► quality metrics
```

- **Live mode** sends the log line to a Hugging Face model and parses its label, confidence, explanation and recommended action.
- **Offline mode** uses hand-written pattern rules instead of a model. It is the default, needs no API key, and always gives the same answer, which keeps demos and tests reliable. If a live call fails, the app falls back to it.
- **Quality tab** compares predictions with labelled logs: accuracy, confusion matrix, per-class precision and recall, and the mistakes themselves.

## What it does not show

The labelled set has 20 made-up log lines. That's enough to exercise the evaluation code, not to judge how well a model detects real attacks. The rules in offline mode were written alongside those examples, so their score says nothing about new logs.

## Run it

```bash
make setup
make run        # opens http://localhost:8501
make test
```

For live mode, copy `.env.example` to `.env`, set `HF_API_KEY` and set `USE_MOCK_MODEL=false`.

| Variable | Default | Meaning |
|---|---|---|
| `HF_API_KEY` | none | Hugging Face key for live mode |
| `USE_MOCK_MODEL` | `true` | Offline rules or live model |
| `STORAGE_PATH` | `data/predictions.csv` | Where results are saved |

## Structure

```text
src/llm_client.py     live and offline classification
src/threat_agent.py   analysis of single lines and batches
src/metrics.py        evaluation
src/storage.py        CSV persistence
src/ui_app.py         Streamlit app
tests/                unit tests
```

[DOCUMENTATION.md](DOCUMENTATION.md) goes into more detail.
