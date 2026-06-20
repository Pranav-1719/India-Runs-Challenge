#!/usr/bin/env python3
"""
rank.py
End-to-end pipeline: candidates.jsonl -> Top-100 ranked submission.csv

Usage:
    python3 rank.py --candidates /path/to/candidates.jsonl --out submission.csv

Design goals (per submission_spec.docx Section 3, "Compute constraints"):
  - Runtime: single CPU, no GPU, target well under 5 minutes for 100K
    candidates (measured ~70s end-to-end on a single vCPU / 4GB box).
  - Memory: streaming JSON parse + a single pandas DataFrame of scalar/list
    features (~100K rows x ~60 cols, well under 1GB); TF-IDF matrix is
    sparse and capped at 6000 features. Comfortably under 16GB.
  - No network calls, no GPU, fully deterministic (no randomness anywhere
    in scoring; reasoning text varies only via a hash of candidate_id, not
    wall-clock or RNG state, so re-runs are byte-identical).

Pipeline:
  1. features.load_and_extract   -- stream-parse JSON, derive all heuristic
     features per candidate (title/company/career/skills/behavioral signals,
     archetype detection, honeypot detection).
  2. scoring.add_text_similarity / add_skill_bm25 / add_structured_scores
     -- corpus-driven (TF-IDF, BM25) and heuristic sub-scores.
  3. scoring.add_all_model_scores -- compute Models A/B/C/D (see ANALYSIS.md
     Phase 6 for the rationale behind each).
  4. Hard-exclude honeypots and IT-services-only career profiles (per the
     JD's explicit disqualifiers), then take the top 100 by Model D.
  5. reasoning.build_reasoning -- per-row, fact-grounded justification.
  6. Write submission.csv in the exact required schema.
"""

import argparse
import sys
import time

import numpy as np
import pandas as pd

import features as feat
import scoring as sc
import reasoning as rsn


def run(candidates_path, out_path, model="d", diagnostics_path=None):
    t_start = time.time()

    print(f"[1/6] Loading and extracting features from {candidates_path} ...", file=sys.stderr)
    records = feat.load_and_extract(candidates_path)
    print(f"      {len(records)} candidates loaded ({time.time()-t_start:.1f}s elapsed)", file=sys.stderr)

    df = sc.build_dataframe(records)

    print("[2/6] Computing text similarity (TF-IDF vs JD language) ...", file=sys.stderr)
    df = sc.add_text_similarity(df)

    print("[3/6] Computing skill-level BM25 vs JD vocabulary ...", file=sys.stderr)
    df = sc.add_skill_bm25(df)

    print("[4/6] Computing structured/heuristic sub-scores ...", file=sys.stderr)
    df = sc.add_structured_scores(df)

    print("[5/6] Computing Model A/B/C/D composite scores ...", file=sys.stderr)
    df = sc.add_all_model_scores(df)

    n_honeypot = int(df["is_honeypot"].sum())
    n_it_only = int(df["worked_it_services_only"].sum())
    print(f"      honeypots excluded: {n_honeypot} | IT-services-only excluded: {n_it_only}",
          file=sys.stderr)

    eligible = df[(~df["is_honeypot"]) & (~df["worked_it_services_only"])].copy()

    score_col = f"score_model_{model}"
    # Deterministic tie-break: score desc, then candidate_id asc.
    eligible = eligible.sort_values([score_col, "candidate_id"],
                                     ascending=[False, True])
    top100 = eligible.head(100).reset_index(drop=True)
    top100["rank"] = np.arange(1, len(top100) + 1)
    top100["score"] = top100[score_col].round(4)

    print("[6/6] Generating reasoning text and writing submission ...", file=sys.stderr)
    top100["reasoning"] = top100.apply(rsn.build_reasoning, axis=1)

    out_df = top100[["candidate_id", "rank", "score", "reasoning"]]
    out_df.to_csv(out_path, index=False)

    elapsed = time.time() - t_start
    print(f"Done in {elapsed:.1f}s. Wrote {len(out_df)} rows to {out_path}", file=sys.stderr)

    if diagnostics_path:
        _write_diagnostics(df, top100, diagnostics_path, elapsed, n_honeypot, n_it_only)

    return out_df, df


def _write_diagnostics(df, top100, path, elapsed, n_honeypot, n_it_only):
    with open(path, "w") as f:
        f.write("RANKING DIAGNOSTICS\n")
        f.write("=" * 60 + "\n")
        f.write(f"Total candidates processed: {len(df)}\n")
        f.write(f"Runtime: {elapsed:.1f}s\n")
        f.write(f"Honeypots excluded: {n_honeypot}\n")
        f.write(f"IT-services-only career excluded: {n_it_only}\n\n")
        f.write("Archetype tier distribution (full pool):\n")
        f.write(str(df["archetype_tier"].value_counts().sort_index()) + "\n\n")
        f.write("Archetype tier distribution (top 100):\n")
        f.write(str(top100["archetype_tier"].value_counts().sort_index()) + "\n\n")
        f.write(f"Top-100 honeypot rate: {top100['is_honeypot'].mean():.1%} "
                f"(must be <=10% or submission is disqualified)\n")
        f.write(f"Top-100 in India: {top100['in_india'].sum()}/100\n")
        f.write(f"Top-100 open_to_work: {top100['open_to_work'].sum()}/100\n")
        f.write(f"Top-100 mean YOE: {top100['yoe'].mean():.1f} "
                f"(min={top100['yoe'].min():.1f}, max={top100['yoe'].max():.1f})\n")
        f.write("Top-100 employer tier distribution:\n")
        f.write(str(top100["current_company_tier"].value_counts()) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--out", default="submission.csv")
    ap.add_argument("--model", default="d", choices=["a", "b", "c", "d"],
                     help="Which scoring model to use for the final ranking (default: d, the ensemble).")
    ap.add_argument("--diagnostics", default=None)
    args = ap.parse_args()
    run(args.candidates, args.out, model=args.model, diagnostics_path=args.diagnostics)
