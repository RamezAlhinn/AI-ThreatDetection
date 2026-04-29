<div align="center">

# AI Threat Detection Agent

> **LLM-powered cybersecurity log analysis with explainable threat detection**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat&logo=python&logoColor=white)]()
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat&logo=streamlit&logoColor=white)]()
[![License](https://img.shields.io/badge/License-MIT-blue)]()
[![Tests](https://img.shields.io/badge/Tests-passing-brightgreen)]()
[![Hugging Face](https://img.shields.io/badge/🤗-Hugging%20Face-FFD21E)]()
[![PRs](https://img.shields.io/badge/PRs-welcome-brightgreen)]()

*A lightweight, demo-ready proof-of-concept for AI-driven cybersecurity threat detection.*

</div>

---

## 📋 Overview

An AI-powered security agent that analyzes log files, detects threats, explains its reasoning, and monitors its own quality. Built as a modular, extensible system with both live API and offline mock modes.

**Key capabilities:**
- 🚀 Interactive web UI (Streamlit) for live analysis
- 🔌 Dual-mode LLM — Hugging Face API or offline mock
- 📊 Built-in quality monitoring with accuracy metrics
- 💾 Lightweight CSV storage (swap to SQLite in one line)
- 🧪 Minimal dependencies, runs in seconds

---

## 🚀 Quick Start

```bash
# One-command setup
make setup

# (Optional) Add API key for live mode
cp .env.example .env
# Edit HF_API_KEY (or leave blank for mock mode)

# Run it
make run
```

Opens at **`http://localhost:8501`**

### Manual setup
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run src/ui_app.py
```

---

## 🏗️ Architecture

```
┌─────────────┐
│   Web UI    │  Streamlit
└──────┬──────┘
       │
       ▼
┌──────────────────┐
│  Threat Agent    │  Orchestrates detection
└────┬─────────────┘
     │
     ├──────────────────┐
     ▼                  ▼
┌─────────────┐   ┌─────────────┐
│ LLM Client  │   │  Storage    │
│ • Real Mode │   │ (CSV/SQLite)│
│ • Mock Mode │   │             │
└──────┬──────┘   └─────────────┘
       │
       ▼
┌──────────────────┐
│  HuggingFace API │  Free-tier LLM
│  (or mock)       │
└──────────────────┘
```

---

## 🧪 Testing

```bash
make test
# or: pytest tests/ -v
```

## 📂 Structure

```
├── src/
│   ├── config.py         # Configuration
│   ├── llm_client.py     # LLM abstraction (real + mock)
│   ├── threat_agent.py   # Core detection logic
│   ├── storage.py        # Persistence layer
│   ├── metrics.py        # Quality monitoring
│   └── ui_app.py         # Streamlit UI
├── data/                 # Sample logs & datasets
├── tests/                # Unit tests
├── Makefile              # Quick commands
└── requirements.txt
```

---

## 🔧 Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `HF_API_KEY` | — | Hugging Face API key (live mode) |
| `USE_MOCK_MODEL` | `true` | Toggle mock/real mode |
| `STORAGE_PATH` | `data/predictions.csv` | Output storage |

---

## 📌 Highlights

- **Evaluation-first**: Built to compare AI frameworks and approaches
- **Explainable**: Every detection includes reasoning and recommended actions
- **Portfolio-ready**: Clean interfaces, abstraction layers, and test coverage
- **Presentation-reliable**: Mock mode works offline with no dependencies

---

## 📜 License

MIT — feel free to reference, fork, or build on it.
