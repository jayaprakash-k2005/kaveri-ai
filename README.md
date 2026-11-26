# Kaveri Exports AI assistant

## About

The Kaveri Exports AI Assistant is a student mini-project for sales teams who need one place to ask questions about company sales data, internal policies, and outside research. Its planned parts are a read-only SQL assistant for sales questions, a document assistant that answers from policy documents with citations, and a research assistant that gathers information with source links.

## Setup

1. Create and activate a virtual environment with `python -m venv .venv`.
2. Install dependencies with `pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and fill in your own LLM settings. Git ignores `.env`; never commit it.
4. Add your Midstone 2 files to `data/raw/`. When the provided `load_db.py` is available in the project root, run `python load_db.py` to build the local database.

## Project layout

| Folder | What is in it |
|---|---|
| `src/` | Application code for the assistant. |
| `prompts/` | Prompts used by the assistant. |
| `eval/` | Evaluation inputs and results. |
| `docs/` | Project and policy documentation. |
| `tests/` | Tests for project behavior. |
| `data/` | Local data, including source files under `data/raw/`. |
