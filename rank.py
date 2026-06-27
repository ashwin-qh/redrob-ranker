import json
import gzip
import os
import sys
import math
import warnings
from datetime import datetime, date

import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ── Configuration ──────────────────────────────────────────────────────────────

CANDIDATES_PATH = "data/candidates.jsonl.gz"
EMBEDDINGS_PATH = "data/candidate_embeddings.npy"
JD_EMBEDDING_PATH = "data/jd_embedding.npy"
META_PATH = "data/candidate_meta.json"
OUTPUT_CSV = "submission.csv"

REFERENCE_DATE = date(2026, 6, 27)  # "today" for recency calculations

# Scoring: semantic as base × behavioral multiplier + structured bonuses
W_EXPERIENCE = 0.05
W_LOCATION = 0.03
W_PRODUCT = 0.02
W_TITLE = 0.05

# JD-targeted experience range
EXP_TARGET = 7.0    # center of "5-9 years" ideal band
EXP_SIGMA = 3.0     # gaussian spread

# Preferred cities (normalized for matching)
PREFERRED_CITIES = {
    "pune", "noida", "mumbai", "delhi", "hyderabad",
    "bangalore", "bengaluru", "gurgaon", "gurugram",
}

# Consulting firms (same list as precompute)
CONSULTING_FIRMS = {
    "TCS", "Infosys", "Wipro", "Cognizant", "Mindtree",
    "Accenture", "Capgemini",
}


# ── Loading ────────────────────────────────────────────────────────────────────

def load_artifacts():
    print("Loading pre-computed artifacts...")
    embeddings = np.load(EMBEDDINGS_PATH)
    jd_embedding = np.load(JD_EMBEDDING_PATH)
    with open(META_PATH, "r") as f:
        meta = json.load(f)
    print(f"  {len(embeddings)} candidate embeddings loaded")
    print(f"  {len(meta['ids'])} IDs, {len(meta['features'])} features")
    return embeddings, jd_embedding, meta


# ── Scoring ────────────────────────────────────────────────────────────────────

def compute_semantic_scores(embeddings, jd_embedding):
    print("Computing semantic similarity...")
    scores = embeddings @ jd_embedding  # dot product (both normalized)
    return scores


def compute_experience_scores(yoe_list):
    scores = []
    for yoe in yoe_list:
        if yoe is None or yoe <= 0:
            scores.append(0.0)
        else:
            scores.append(math.exp(-0.5 * ((yoe - EXP_TARGET) / EXP_SIGMA) ** 2))
    return np.array(scores)


def compute_behavioral_scores(signals):
    scores = []
    for s in signals:
        # open_to_work (0.6-1.0)
        open_factor = 1.0 if s.get("open_to_work_flag") else 0.6

        # recruiter_response_rate (0.0-1.0)
        response_factor = s.get("recruiter_response_rate", 0.5)

        # recency: days since last active (decay over 1 year)
        last_active = s.get("last_active_date", "")
        if last_active:
            try:
                last_date = datetime.strptime(last_active, "%Y-%m-%d").date()
                days_since = (REFERENCE_DATE - last_date).days
                recency_factor = max(0.0, 1.0 - days_since / 365.0)
            except (ValueError, TypeError):
                recency_factor = 0.5
        else:
            recency_factor = 0.5

        # notice_period_days
        notice = s.get("notice_period_days", 0)
        if notice <= 30:
            notice_factor = 1.0
        elif notice <= 60:
            notice_factor = 0.7
        else:
            notice_factor = 0.3

        # github_activity_score (-1 to 100)
        github = s.get("github_activity_score", -1)
        if github >= 0:
            github_factor = min(1.0, github / 100.0)
        else:
            github_factor = 0.5  # no GitHub linked → neutral

        # Composite (average of 5 factors)
        behavioral = (
            open_factor + response_factor + recency_factor
            + notice_factor + github_factor
        ) / 5.0

        scores.append(behavioral)
    return np.array(scores)


def compute_product_bonuses(features):
    bonuses = []
    for f in features:
        industry = (f.get("current_industry") or "").lower()
        company = (f.get("current_company") or "").lower()

        # Product company bonus if not at a consulting firm
        is_consulting = company in {c.lower() for c in CONSULTING_FIRMS}
        is_services = "service" in industry or "consult" in industry

        if not is_consulting and not is_services:
            bonuses.append(1.0)  # full bonus weight
        else:
            bonuses.append(0.0)
    return np.array(bonuses)


def compute_location_bonuses(features):
    bonuses = []
    for f in features:
        loc = (f.get("location") or "").lower()
        country = (f.get("country") or "").lower()

        in_preferred_city = any(city in loc for city in PREFERRED_CITIES)
        in_india = country == "india"

        if in_preferred_city:
            bonuses.append(1.0)
        elif in_india:
            bonuses.append(0.5)  # India-based but not preferred city
        else:
            bonuses.append(0.0)
    return np.array(bonuses)


RELEVANT_TITLE_TERMS = {
    "engineer", "scientist", "developer", "architect", "researcher",
    "ml", "ai", "machine learning", "deep learning", "data scientist",
    "nlp", "llm", "search", "recommendation", "ranking", "intelligence",
}
IRRELEVANT_TITLE_TERMS = {
    "hr", "manager", "business", "analyst", "marketing", "sales",
    "finance", "accountant", "operation", "support", "recruiter",
    "designer", "content", "writer", "administrative",
}


def compute_title_scores(features):
    scores = []
    for f in features:
        title = (f.get("current_title") or "").lower()
        score = 0.3  # neutral baseline (slightly penalized)
        for term in RELEVANT_TITLE_TERMS:
            if term in title:
                score += 0.2
        for term in IRRELEVANT_TITLE_TERMS:
            if term in title:
                score -= 0.25
        scores.append(max(0.0, min(1.0, score)))
    return np.array(scores)


def compute_final_scores(semantic, experience, behavioral, product, location, title):
    # Semantic score as base × behavioral multiplier + structured bonuses
    # behavioral is a multiplier (0.3–1.0) penalizing unavailable candidates
    # structured bonuses add minor boosts for experience fit, title match, product & location
    return (
        semantic * behavioral
        + W_EXPERIENCE * experience
        + W_TITLE * title
        + W_PRODUCT * product
        + W_LOCATION * location
    )


# ── Reasoning ──────────────────────────────────────────────────────────────────

def load_candidates_for_reasoning(ranked_ids):
    """Load full candidate profiles for the top 100 from the gzip."""
    target = set(ranked_ids)
    candidates = {}
    with gzip.open(CANDIDATES_PATH, "rt", encoding="utf-8") as f:
        for line in f:
            cand = json.loads(line)
            cid = cand["candidate_id"]
            if cid in target:
                candidates[cid] = cand
                if len(candidates) == len(target):
                    break
    print(f"  Loaded {len(candidates)} candidate profiles for reasoning")
    return candidates


def generate_reasoning(cand, features, rank, score):
    """Generate 1-2 sentence reasoning using actual candidate facts."""
    profile = cand.get("profile", {})
    history = cand.get("career_history", [])
    skills = cand.get("skills", [])
    rs = cand.get("redrob_signals", {})

    title = profile.get("current_title", "professional")
    yoe = profile.get("years_of_experience", 0)
    loc = profile.get("location", "")
    industry = profile.get("current_industry", "")
    notice = rs.get("notice_period_days", 0)

    # Strength: relevant skills
    relevant_skills = {"embedding", "retrieval", "ranking", "rag", "llm",
                       "sentence-transformers", "vector", "search",
                       "recommendation", "nlp", "pytorch", "tensorflow",
                       "machine learning", "deep learning", "fine-tun",
                       "information retrieval", "semantic", "neural"}
    matched_skills = []
    for s in skills:
        name = s.get("name", "").lower()
        prof = s.get("proficiency", "")
        if any(term in name for term in relevant_skills):
            matched_skills.append(f"{s['name']} ({prof})")

    # Strength: product-company experience
    product_history = False
    has_consulting = False
    for job in history:
        company = job.get("company", "")
        if company in CONSULTING_FIRMS:
            has_consulting = True
        else:
            product_history = True

    # Strength: GitHub activity
    github = rs.get("github_activity_score", -1)
    has_github = github > 0

    # Concerns
    concerns = []
    if notice > 30:
        concerns.append(f"notice period {notice}d")
    if has_consulting:
        concerns.append("consulting background")
    if not rs.get("open_to_work_flag", True):
        concerns.append("not open to work")
    last_active = rs.get("last_active_date", "")
    if last_active:
        try:
            days_since = (REFERENCE_DATE - datetime.strptime(last_active, "%Y-%m-%d").date()).days
            if days_since > 90:
                concerns.append(f"stale profile ({days_since}d since login)")
        except (ValueError, TypeError):
            pass
    if not rs.get("willing_to_relocate", True) and "pune" not in loc.lower() and "noida" not in loc.lower():
        concerns.append("not willing to relocate")

    # Build strength phrase
    strengths = []
    if matched_skills:
        strengths.append(f"skills in {'/'.join(matched_skills[:3])}")
    if product_history:
        strengths.append("product-company experience")
    if has_github:
        strengths.append("active on GitHub")
    strength_str = "; ".join(strengths) if strengths else "relevant background"

    # Build location context
    loc_str = f"{loc}-based" if loc else "location unspecified"

    # Build concern string
    concern_str = ""
    if concerns:
        concern_str = f" Concern: {', '.join(concerns[:2])}."

    reasoning = (
        f"{title} with {int(yoe)}yr {strength_str}; "
        f"{loc_str}.{concern_str}"
    )

    return reasoning


# ── CSV output ────────────────────────────────────────────────────────────────

def write_submission(ranked_ids, scores, reasonings):
    print(f"\nWriting submission to {OUTPUT_CSV} ...")
    with open(OUTPUT_CSV, "w", encoding="utf-8") as f:
        f.write("candidate_id,rank,score,reasoning\n")
        for rank, (cid, score, reasoning) in enumerate(
            zip(ranked_ids, scores, reasonings), start=1
        ):
            escaped_reason = reasoning.replace('"', '""')
            f.write(f'{cid},{rank},{score:.6f},"{escaped_reason}"\n')
    print(f"  Written {len(ranked_ids)} rows")


# ── Validation helpers ────────────────────────────────────────────────────────

def check_submission(ranked_ids, scores):
    assert len(ranked_ids) == 100, f"Expected 100 rows, got {len(ranked_ids)}"
    assert len(set(ranked_ids)) == 100, "Duplicate candidate IDs found"
    # Check monotonic non-increasing (allowing equal scores)
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1] or abs(scores[i] - scores[i + 1]) < 1e-10, \
            f"Score at rank {i+1} ({scores[i]}) < rank {i+2} ({scores[i+1]})"
    assert all(1 <= rank <= 100 for rank in range(1, 101)), "Ranks must be 1-100"
    print("  ✓ Monotonic scores")
    print("  ✓ 100 unique candidates")
    print("  ✓ All ranks 1-100")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Redrob Ranker — Ranking Pipeline")
    print("(CPU only, 5-minute budget)")
    print("=" * 60)

    # 1. Load artifacts
    embeddings, jd_embedding, meta = load_artifacts()
    features = meta["features"]
    signals = meta["signals"]
    ids = meta["ids"]

    # 2. Semantic similarity
    semantic = compute_semantic_scores(embeddings, jd_embedding)

    # 3. Structured feature scores
    print("Computing structured scores...")
    experience = compute_experience_scores([f["years_of_experience"] for f in features])
    behavioral = compute_behavioral_scores(signals)
    product = compute_product_bonuses(features)
    location = compute_location_bonuses(features)
    title = compute_title_scores(features)

    # 4. Combined score
    print("Computing final scores...")
    final_scores = compute_final_scores(semantic, experience, behavioral, product, location, title)

    # 5. Rank and select top 100 (tie-break by candidate_id ascending)
    print("Ranking candidates with tie-breaking...")
    # Sort by (rounded_score desc, candidate_id asc) for deterministic ties
    # Round to 6dp so CSV output matches sort key exactly
    sort_tuples = [
        (-round(float(final_scores[i]), 6), ids[i], i, float(final_scores[i]))
        for i in range(len(ids))
    ]
    sort_tuples.sort()
    top_100_indices = [t[2] for t in sort_tuples[:100]]
    top_100_ids = [ids[i] for i in top_100_indices]
    # Use the rounded score for output to match sort key
    top_100_scores = [round(float(final_scores[i]), 6) for i in top_100_indices]
    top_100_features = [features[i] for i in top_100_indices]

    print(f"  Score range: {top_100_scores[-1]:.4f} – {top_100_scores[0]:.4f}")

    # 6. Load raw profiles for reasoning (top 100 only)
    print("Generating reasoning...")
    candidates = load_candidates_for_reasoning(top_100_ids)

    reasonings = []
    for rank, cid in enumerate(top_100_ids, start=1):
        cand = candidates.get(cid, {})
        f = top_100_features[rank - 1]
        reasonings.append(generate_reasoning(cand, f, rank, top_100_scores[rank - 1]))

    # 7. Write CSV
    write_submission(top_100_ids, top_100_scores, reasonings)

    # 8. Validate
    check_submission(top_100_ids, top_100_scores)

    print(f"\n{'=' * 60}")
    print(f"Submission written to {OUTPUT_CSV}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
