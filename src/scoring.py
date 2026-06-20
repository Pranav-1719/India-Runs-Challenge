"""
scoring.py
Turns the feature dicts from features.py into the four candidate ranking
models described in ANALYSIS.md (Phase 6), and produces the final composite
score used for the submission.

All sub-scores are normalized to roughly [0, 1] before combination so that
weights are interpretable as "share of the decision."
"""

import re
from datetime import date

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

import features as feat

TODAY = date(2026, 6, 17)

# JD passages used as the text-similarity "query" (Phase 2 grounding).
# Concatenating the must-have skills section + the "how to read between the
# lines" section gives a query that is dense in the exact signal the JD says
# matters most, without diluting it with the JD's narrative scaffolding.
JD_QUERY_TEXT = """
Production experience with embeddings-based retrieval systems
sentence-transformers OpenAI embeddings BGE E5 deployed to real users
embedding drift index refresh retrieval-quality regression in production.
Production experience with vector databases or hybrid search infrastructure
Pinecone Weaviate Qdrant Milvus OpenSearch Elasticsearch FAISS operational
experience. Strong Python code quality. Hands-on experience designing
evaluation frameworks for ranking systems NDCG MRR MAP offline-to-online
correlation A/B test interpretation. LLM fine-tuning LoRA QLoRA PEFT
learning-to-rank models XGBoost neural distributed systems large-scale
inference optimization open-source contributions AI ML. Own the ranking
retrieval and matching systems that decide what recruiters see and what
candidates see. Shipped end-to-end ranking search or recommendation system
to real users at meaningful scale. Strong opinions about retrieval hybrid
vs dense evaluation offline vs online LLM integration fine-tune vs prompt.
"""


def _minmax(s):
    s = np.asarray(s, dtype=float)
    lo, hi = np.nanmin(s), np.nanmax(s)
    if hi - lo < 1e-9:
        return np.zeros_like(s)
    return (s - lo) / (hi - lo)


def _clip01(x):
    return np.clip(x, 0.0, 1.0)


def build_dataframe(records):
    df = pd.DataFrame(records)
    return df


def add_text_similarity(df):
    """Model-C component: TF-IDF cosine similarity of full profile text
    against the JD's own language. Fit on the full candidate corpus so the
    IDF weighting reflects this dataset's actual vocabulary (e.g. it
    correctly down-weights "Python" and up-weights "Qdrant")."""
    corpus = (df["text"] + " " + df["skill_text"]).tolist()
    vec = TfidfVectorizer(max_features=6000, ngram_range=(1, 2),
                           min_df=2, stop_words="english")
    X = vec.fit_transform(corpus)
    q = vec.transform([JD_QUERY_TEXT.lower()])
    # cosine sim against a single query = normalized dot product
    X_norm = np.sqrt(X.multiply(X).sum(axis=1)).A.ravel()
    q_norm = np.sqrt(q.multiply(q).sum())
    dot = X.dot(q.T).toarray().ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        sim = np.where(X_norm * q_norm > 0, dot / (X_norm * q_norm + 1e-12), 0.0)
    df["text_similarity"] = _minmax(sim)
    return df


def add_skill_bm25(df):
    """Lightweight BM25-style score of each candidate's *skill list* against
    the canonical JD skill vocabulary, IDF-weighted by true rarity in this
    100K-candidate pool (rare, highly-specific skills like 'Qdrant' count
    for much more than common ones)."""
    N = len(df)
    skill_doc_freq = {}
    for names in df["skill_names"]:
        seen = set(n.lower() for n in names)
        for term in feat.ALL_JD_SKILLS:
            if any(term in n for n in seen):
                skill_doc_freq[term] = skill_doc_freq.get(term, 0) + 1
    idf = {
        term: np.log(1 + (N - df_count + 0.5) / (df_count + 0.5))
        for term, df_count in skill_doc_freq.items()
    }
    k1 = 1.5

    def score_row(names):
        seen = " ".join(n.lower() for n in names)
        s = 0.0
        for term, term_idf in idf.items():
            tf = seen.count(term)
            if tf:
                s += term_idf * (tf * (k1 + 1)) / (tf + k1)
        return s

    raw = df["skill_names"].apply(score_row)
    df["skill_bm25"] = _minmax(raw)
    return df


def add_structured_scores(df):
    yoe = df["yoe"].astype(float)

    # --- seniority_fit: band around 5-9 yrs, soft decay outside ---------
    def yoe_band(y):
        if 5 <= y <= 9:
            return 1.0
        if y < 5:
            return max(0.0, 1.0 - (5 - y) / 4.0)   # 0 at yoe<=1
        return max(0.0, 1.0 - (y - 9) / 9.0)        # 0 at yoe>=18
    seniority_yoe = yoe.apply(yoe_band)
    senior_title = df["title_lower"].apply(
        lambda t: 1.0 if any(w in t for w in feat.SENIOR_TITLE_WORDS) else 0.4
    )
    df["seniority_fit"] = _clip01(0.7 * seniority_yoe + 0.3 * senior_title)

    # --- domain_fit: keyword density + skill hits + archetype prior -----
    kw_total = (df["kw_search_ranking"] + df["kw_ir_infra"] + df["kw_llm_rag"])
    kw_score = _minmax(np.log1p(kw_total))
    skill_hit_score = _minmax(2 * df["must_have_skill_hits"] + df["nice_have_skill_hits"])
    archetype_prior = df["archetype_tier"].map({5: 1.0, 4: 0.75, 3: 0.5,
                                                 2: 0.25, 1: 0.1, 0: 0.0})
    df["domain_fit"] = _clip01(0.40 * kw_score + 0.30 * skill_hit_score
                               + 0.30 * archetype_prior)

    # --- production_vs_research ------------------------------------------
    prod_score = _minmax(np.log1p(df["kw_mlops_production"]))
    research_only_penalty = _minmax(df["kw_research_only"])
    cv_only_penalty = np.where(
        (df["kw_cv_speech_robotics"] > 0) & (df["kw_search_ranking"] == 0)
        & (df["kw_llm_rag"] == 0),
        0.3, 0.0,
    )
    df["production_vs_research"] = _clip01(
        0.7 * prod_score - 0.2 * research_only_penalty - cv_only_penalty + 0.3
    )

    # --- employer_quality ---------------------------------------------
    tier_map = {"ai_native": 1.0, "global_elite": 0.9, "product_unicorn": 0.8,
                "it_services": 0.3, "fictional_filler": 0.15, "other": 0.5}
    df["employer_quality"] = df["current_company_tier"].map(tier_map)

    # --- leadership_mentoring -------------------------------------------
    df["leadership_mentoring"] = _clip01(_minmax(np.log1p(df["kw_leadership"])))

    # --- location_fit ----------------------------------------------------
    def loc_fit(row):
        if row["in_india"] and row["in_tier1_city"]:
            return 1.0
        if row["in_india"]:
            return 0.8
        if row["willing_to_relocate"]:
            return 0.5
        return 0.1
    df["location_fit"] = df.apply(loc_fit, axis=1)

    # --- stability_fit (anti title-chasing) ------------------------------
    hop_ratio = df["short_stints"] / df["num_career"].replace(0, 1)
    df["stability_fit"] = _clip01(1.0 - hop_ratio)

    # --- open_source_validation -------------------------------------------
    gh = df["github_activity_score"].astype(float)
    gh_score = np.where(gh < 0, 0.4, _minmax(gh))
    oss_kw_score = _minmax(np.log1p(df["kw_oss"]))
    df["open_source_validation"] = _clip01(0.5 * gh_score + 0.5 * oss_kw_score)

    # --- behavioral_availability ------------------------------------------
    def days_since(date_str):
        try:
            y, m, d = (int(x) for x in date_str.split("-"))
            return (TODAY - date(y, m, d)).days
        except Exception:
            return 9999
    recency_days = df["last_active_date"].apply(days_since)
    recency_score = np.clip(1.0 - recency_days / 180.0, 0.0, 1.0)
    notice = df["notice_period_days"].astype(float)
    notice_score = np.where(notice <= 30, 1.0,
                             np.clip(1.0 - (notice - 30) / 90.0, 0.3, 1.0))
    open_score = df["open_to_work"].astype(float)
    resp_score = df["recruiter_response_rate"].astype(float)
    interview_score = df["interview_completion_rate"].astype(float)
    offer = df["offer_acceptance_rate"].astype(float)
    offer_score = np.where(offer < 0, 0.6, offer)
    df["behavioral_availability"] = _clip01(
        0.30 * open_score + 0.20 * recency_score + 0.20 * resp_score
        + 0.15 * interview_score + 0.10 * notice_score + 0.05 * offer_score
    )

    # The JD is explicit that availability should act as a *down-weight* on
    # an otherwise strong profile ("a perfect-on-paper candidate who hasn't
    # logged in for 6 months ... is, for hiring purposes, not actually
    # available. Down-weight them appropriately."). A small additive term
    # is too weak to do this against a dominant domain/seniority signal, so
    # we also expose a multiplicative factor in [0.5, 1.0]: candidates with
    # the worst availability profile lose up to half their otherwise-earned
    # score, while well-engaged candidates are unaffected.
    df["availability_multiplier"] = 0.5 + 0.5 * df["behavioral_availability"]

    # --- risk_penalty -------------------------------------------------
    mass_overclaim = np.where(df["expert_count"] >= 8, 0.05, 0.0)
    assessment_risk = np.minimum(df["assessment_mismatches"] * 0.08, 0.25)
    df["risk_penalty"] = mass_overclaim + assessment_risk

    return df


WEIGHTS_MODEL_D = dict(
    domain_fit=0.20, skill_bm25=0.12, text_similarity=0.10,
    seniority_fit=0.13, production_vs_research=0.10, employer_quality=0.08,
    leadership_mentoring=0.05, location_fit=0.07, stability_fit=0.05,
    open_source_validation=0.04, behavioral_availability=0.06,
)
WEIGHTS_MODEL_A = dict(  # pure recruiter / literal-skills reading
    domain_fit=0.30, skill_bm25=0.18, text_similarity=0.10,
    seniority_fit=0.18, production_vs_research=0.12, employer_quality=0.08,
    leadership_mentoring=0.02, location_fit=0.02, stability_fit=0.00,
    open_source_validation=0.00, behavioral_availability=0.00,
)
WEIGHTS_MODEL_B = dict(  # behavior-weighted: who can actually be hired
    domain_fit=0.14, skill_bm25=0.08, text_similarity=0.06,
    seniority_fit=0.10, production_vs_research=0.08, employer_quality=0.06,
    leadership_mentoring=0.03, location_fit=0.13, stability_fit=0.10,
    open_source_validation=0.02, behavioral_availability=0.20,
)
WEIGHTS_MODEL_C = dict(  # pure search-relevance / IR matching
    domain_fit=0.30, skill_bm25=0.30, text_similarity=0.30,
    seniority_fit=0.05, production_vs_research=0.05, employer_quality=0.00,
    leadership_mentoring=0.00, location_fit=0.00, stability_fit=0.00,
    open_source_validation=0.00, behavioral_availability=0.00,
)


def composite(df, weights, use_availability_multiplier=False):
    s = np.zeros(len(df))
    for col, w in weights.items():
        s += w * df[col].astype(float).values
    if use_availability_multiplier:
        s = s * df["availability_multiplier"].astype(float).values
    return s - df["risk_penalty"].astype(float).values


def add_all_model_scores(df):
    df["score_model_a"] = composite(df, WEIGHTS_MODEL_A, use_availability_multiplier=False)
    df["score_model_b"] = composite(df, WEIGHTS_MODEL_B, use_availability_multiplier=True)
    df["score_model_c"] = composite(df, WEIGHTS_MODEL_C, use_availability_multiplier=False)
    df["score_model_d"] = composite(df, WEIGHTS_MODEL_D, use_availability_multiplier=True)
    return df
