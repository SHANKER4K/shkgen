# AGENTS.md — shkgen_last

Learning portfolio project. Islamic QA System with Streamlit.

## Entrypoints

- `app.py` — Streamlit UI (two tabs: Islamic BM25 + Transformer DistilBERT)
- `lightweight_qa_system.py` — BM25/TF-IDF ranker, Arabic preprocessor, dataset loader
- `transformer_qa.py` — BM25Okapi + DistilBERT QA pipeline

## Running

```bash
source /home/shk/Documents/projects/python/shkreco/face_venv/bin/activate  # bash
source /home/shk/Documents/projects/python/shkreco/face_venv/bin/activate.fish  # fish
streamlit run app.py
```

The root `.venv/` is not used.

## Virtual env

`face_venv` at `/home/shk/Documents/projects/python/shkreco/face_venv/` (Python 3.11). Has torch 2.12, transformers 4.57, rank_bm25, streamlit 1.57.

## Dataset

Default: Kaggle Islamic Fatwa (51k Q&A pairs). Cached at `~/.cache/kagglehub/...`. Falls back to kagglehub download, then returns empty DataFrame if both fail.

Custom CSV: must have `question` and `answer` columns (optional: `category`).

## Arabic Preprocessing (`ArabicTextPreprocessor`)

Pipeline order in `normalize_text()`:
1. `remove_diacritics` — strip `[\u064B-\u0652]` (tashkeel)
2. `normalize_arabic` — أإآ→ا, ة→ه, ى→ي
3. `remove_punctuation_and_repeats` — strip non-Arabic, kashida, reduce `(.)\1{2,}`→`\1\1`
4. Collapse whitespace

No stopword removal. English-only fallback in TransformerQA uses `str.lower().split()`.

## Transformer QA quirk

DistilBERT is English-only (SQuAD). Arabic queries retrieve BM25Okapi results correctly but DistilBERT confidence ~0 — expected. Pass `device="cpu"` to pipeline constructor (required for PyTorch 2.12+ meta-tensor handling).

## Project conventions

- No tests, no linting, no typechecking, no CI, no pre-commit
- `pyproject.toml` deps are stale; `requirements.txt` is source of truth
- `load_default_dataset()` catches all exceptions silently — empty DataFrame if dataset unavailable
- `IslamicQASystem.__init__` accepts `data_path=` (CSV path) or `data=` (DataFrame)
