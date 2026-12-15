# Multi-Video Context Understanding (MVCU)

Evidence-grounded multi-video analysis, relationship detection, grouping, sequence ordering, unified explanation synthesis, and NLI verification.

## Architecture
```
Upload -> Ingest -> Audio (ffmpeg+Whisper) --+
                 -> Visual (scenes+VLM+OCR) -+-> Per-video context (LLM, timestamped)
                                               |
             Relationship detection <---------+  (embeddings + entity overlap + LLM judge)
                   |
             Grouping (agglomerative) -> Sequence ordering
                   |
             Cross-video retrieval (FAISS) -> Unified explanation [video, start-end]
                   |
             Verification (atomic claims, NLI judge) -> flag/remove/regenerate
                   |
             JSON store (data/videos, data/groups) -> FastAPI -> Streamlit UI
```
Each box is a package under `app/` that depends only on `app/schemas.py`.

## Layout
`app/{ingest,audio,visual,context,relations,grouping,sequence,explain,verify,llm}`
`ui/` (Streamlit) | `eval/` (test set, baseline, ablations) | `data/` (JSON outputs) | `tests/`

## Run Tests
```bash
python -m pytest tests -q
```

