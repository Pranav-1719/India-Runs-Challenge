# Redrob Candidate Ranking — Code Package

Full methodology, JD reverse-engineering, trap analysis, model comparison, and
self-critique: see **ANALYSIS.md**. This README only covers running the code.

## Run it

```bash
pip install -r requirements.txt
python3 rank.py --candidates /path/to/candidates.jsonl --out submission.csv --diagnostics diagnostics.txt
```

Optional: `--model {a,b,c,d}` to produce the submission from any of the four
models discussed in ANALYSIS.md Phase 6 (default `d`, the ensemble actually
submitted).

## Files

| File | Role |
|---|---|
| `features.py` | Streams `candidates.jsonl`, derives every heuristic feature per candidate (archetype detection, honeypot detection, company-tier mapping, keyword densities, etc.). |
| `scoring.py` | TF-IDF text similarity, BM25 skill matching, the eleven structured sub-scores, and the four composite models (A/B/C/D). |
| `reasoning.py` | Generates the fact-grounded, rank-toned `reasoning` column. |
| `rank.py` | Orchestrates the above end-to-end and writes `submission.csv`. |
| `ANALYSIS.md` | The full 8-phase writeup: dataset audit, JD reverse-engineering, candidate scoring rationale, trap/honeypot detection methodology, model comparison with empirical evidence, final ranking diagnostics, competition strategy, and self-critique. |

## Compute footprint (measured on a 1-vCPU / 4GB sandbox)
~50-65s wall-clock, ~2.4GB peak RSS, 100% CPU, zero network calls, fully
deterministic — comfortably inside the 5min / 16GB / CPU-only / offline
constraints in `submission_spec.docx` §3.
