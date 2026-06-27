import json
import gzip
import os
import sys
import zipfile
import xml.etree.ElementTree as ET
import subprocess
import numpy as np
from sentence_transformers import SentenceTransformer


# ── Configuration ──────────────────────────────────────────────────────────────

CANDIDATES_PATH = "data/candidates.jsonl.gz"
JD_PATH = "data/job_description.txt"
OUTPUT_EMBEDDINGS = "data/candidate_embeddings.npy"
OUTPUT_JD_EMBEDDING = "data/jd_embedding.npy"
OUTPUT_META = "data/candidate_meta.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIM = 384
BATCH_SIZE = 128

# Consulting firms the JD explicitly flags for this product role
# Source: job_description.docx — "...people who have only worked at
# consulting firms (TCS, Infosys, Wipro, Accenture, Cognizant,
# Capgemini, etc.) in their entire career."
CONSULTING_FIRMS = {
    "TCS", "Infosys", "Wipro", "Cognizant", "Mindtree",
    "Accenture", "Capgemini"
}

# Automatically select best available device for precomputation
# (Ranking step later will force CPU to respect contest constraints)
def _pick_device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# ── Stage 1: Filtering ─────────────────────────────────────────────────────────

def load_and_filter_candidates(filepath):
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found.", file=sys.stderr)
        sys.exit(1)

    print(f"Loading candidates from {filepath} ...")
    valid_candidates = []
    dropped_honeypots = 0
    dropped_consulting = 0
    total = 0

    with gzip.open(filepath, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total += 1
            cand = json.loads(line)
            profile = cand.get("profile", {})
            history = cand.get("career_history", [])
            skills = cand.get("skills", [])

            # ── Filter 1: Honeypot detection ──
            # Candidates with demonstrably impossible skill claims:
            #   (a) Expert proficiency with 0 months duration (construction artifact)
            #   (b) Advanced/Expert skill duration > career + 60 months (5+ yr excess)
            #   (c) yoe <= 1 but advanced/expert skills exceeding total career
            yoe = profile.get("years_of_experience", 0)
            yoe_months = yoe * 12
            is_honeypot = False
            for s in skills:
                p = s.get("proficiency")
                d = s.get("duration_months", 0)
                if p == "expert" and d <= 0:
                    is_honeypot = True
                    break
                if p in ("advanced", "expert") and d > max(yoe_months + 60, 72):
                    is_honeypot = True
                    break
            if not is_honeypot and yoe <= 1:
                for s in skills:
                    if s.get("proficiency") in ("advanced", "expert") and s.get("duration_months", 0) > yoe_months:
                        is_honeypot = True
                        break
            if is_honeypot:
                dropped_honeypots += 1
                continue

            # ── Filter 2: Entire career at consulting firms ──
            # JD explicitly rejects candidates whose entire career is at
            # IT services/consulting firms with no product-company experience.
            if history:
                all_consulting = all(
                    job.get("company") in CONSULTING_FIRMS for job in history
                )
                if all_consulting:
                    dropped_consulting += 1
                    continue

            valid_candidates.append(cand)

    print(f"\nFiltering results:")
    print(f"  Total candidates read:      {total}")
    print(f"  Dropped (honeypots):        {dropped_honeypots}")
    print(f"  Dropped (consulting-only):  {dropped_consulting}")
    print(f"  Remaining for embedding:    {len(valid_candidates)}")
    return valid_candidates


# ── Stage 2: Semantic text-block construction ─────────────────────────────────

def build_text_blocks(candidates):
    texts = []
    ids = []
    signals = []
    features = []

    for cand in candidates:
        profile = cand.get("profile", {})

        # Core narrative
        headline = profile.get("headline", "") or ""
        summary = profile.get("summary", "") or ""

        # Skills with proficiency (more signal than names alone)
        skills_list = cand.get("skills", [])
        if skills_list:
            skill_parts = (
                f"{s['name']} ({s.get('proficiency', 'unknown')})"
                for s in skills_list
            )
            skills_text = "Skills: " + ", ".join(skill_parts) + "."
        else:
            skills_text = ""

        # Career history — title + company + truncated description
        career_parts = []
        for job in cand.get("career_history", []):
            desc = job.get("description", "") or ""
            if len(desc) > 250:
                desc = desc[:250] + "..."
            career_parts.append(
                f"Role: {job.get('title')} at {job.get('company')}. {desc}"
            )
        career_text = " ".join(career_parts)

        # Combined semantic block
        block = f"{headline}. {summary} {skills_text} {career_text}".strip()
        # Collapse multiple whitespace
        block = " ".join(block.split())

        texts.append(block)
        ids.append(cand["candidate_id"])
        signals.append(cand.get("redrob_signals", {}))

        # Structured features the ranker will use alongside embeddings
        rs = cand.get("redrob_signals", {})
        features.append({
            "years_of_experience": profile.get("years_of_experience"),
            "current_title": profile.get("current_title", ""),
            "current_company": profile.get("current_company", ""),
            "current_industry": profile.get("current_industry", ""),
            "location": profile.get("location", ""),
            "country": profile.get("country", ""),
            "notice_period_days": rs.get("notice_period_days"),
            "open_to_work": rs.get("open_to_work_flag"),
            "recruiter_response_rate": rs.get("recruiter_response_rate"),
            "last_active_date": rs.get("last_active_date", ""),
            "willing_to_relocate": rs.get("willing_to_relocate"),
            "expected_salary_min": rs.get("expected_salary_range_inr_lpa", {}).get("min"),
            "expected_salary_max": rs.get("expected_salary_range_inr_lpa", {}).get("max"),
        })

    return texts, ids, signals, features


# ── JD text loader (portable: macOS textutil + zipfile fallback) ───────────────

def load_jd_text(path):
    if not os.path.exists(path) and path.endswith(".txt"):
        # Maybe the .docx exists but the .txt wasn't extracted yet
        docx_path = path.replace(".txt", ".docx")
        if os.path.exists(docx_path):
            path = docx_path

    if not os.path.exists(path):
        print(f"Warning: JD file not found at '{path}'. Using placeholder.", file=sys.stderr)
        return "Senior AI Engineer role requiring embeddings, retrieval, ranking, and LLM experience."

    # Plain text — fast path
    if path.endswith(".txt"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    # .docx — try macOS textutil first, then zipfile fallback
    if path.endswith(".docx"):
        try:
            result = subprocess.run(
                ["textutil", "-convert", "txt", "-stdout", path],
                capture_output=True, text=True, timeout=30,
            )
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except (FileNotFoundError, subprocess.TimeoutExpired):
            pass

        # Fallback: parse docx as zip
        try:
            with zipfile.ZipFile(path) as z:
                tree = ET.parse(z.open("word/document.xml"))
                ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
                paras = []
                for p in tree.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"):
                    parts = []
                    for t in p.iter("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"):
                        if t.text:
                            parts.append(t.text)
                    if parts:
                        paras.append("".join(parts))
                return "\n".join(paras)
        except Exception as e:
            print(f"Warning: Could not parse .docx ({e}). Using fallback text.", file=sys.stderr)
            return "Senior AI Engineer role requiring embeddings, retrieval, ranking, and LLM experience."

    return ""


# ── Stage 3: Embedding generation ────────────────────────────────────────────

def generate_and_save_embeddings(valid_candidates):
    print("\n" + "=" * 60)
    print("Stage 2: Constructing semantic text blocks")
    print("=" * 60)
    texts, ids, signals, features = build_text_blocks(valid_candidates)

    # Sanity check
    empty_blocks = sum(1 for t in texts if len(t) < 20)
    if empty_blocks:
        print(f"  Warning: {empty_blocks} candidates have very short text blocks.")

    print(f"  Text blocks built: {len(texts)}")
    print(f"  Avg length:        {sum(len(t) for t in texts) // len(texts):,} chars")
    print(f"  Sample:\n    {texts[0][:200]}...\n")

    # ── Load model (CPU forced) ──
    device = _pick_device()
    print(f"Stage 3: Loading embedding model (device={device})...")
    model = SentenceTransformer(EMBEDDING_MODEL, device=device)
    print(f"  Model: {EMBEDDING_MODEL}")
    print(f"  Max sequence length: {model.max_seq_length} tokens")

    # ── Embed candidates ──
    print(f"\nEmbedding {len(texts)} candidates (batch_size={BATCH_SIZE}, device={device})...")
    candidate_embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=BATCH_SIZE,
    )
    print(f"  Embeddings shape: {candidate_embeddings.shape}")
    assert candidate_embeddings.shape == (len(texts), EMBEDDING_DIM), (
        f"Unexpected embedding shape: {candidate_embeddings.shape}"
    )

    # ── Embed job description ──
    print("\nEmbedding job description...")
    jd_text = load_jd_text(JD_PATH)
    print(f"  JD text length: {len(jd_text):,} chars")

    jd_embedding = model.encode(
        jd_text,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    print(f"  JD embedding shape: {jd_embedding.shape}")

    # ── Validate no NaN embeddings ──
    if np.any(np.isnan(candidate_embeddings)):
        nan_count = np.sum(np.isnan(candidate_embeddings))
        print(f"  ERROR: {nan_count} NaN values in candidate embeddings!", file=sys.stderr)
        sys.exit(1)

    # ── Save artifacts ──
    print(f"\nSaving artifacts to data/ ...")
    np.save(OUTPUT_EMBEDDINGS, candidate_embeddings)
    np.save(OUTPUT_JD_EMBEDDING, jd_embedding)

    meta = {
        "ids": ids,
        "signals": signals,
        "features": features,
    }
    with open(OUTPUT_META, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False)

    candidate_mb = candidate_embeddings.nbytes / 1e6
    jd_mb = jd_embedding.nbytes / 1e6
    print(f"\n{'=' * 60}")
    print("Pre-computation complete!")
    print(f"{'=' * 60}")
    print(f"  {OUTPUT_EMBEDDINGS}        ({candidate_mb:.1f} MB)")
    print(f"  {OUTPUT_JD_EMBEDDING}     ({jd_mb:.1f} MB)")
    print(f"  {OUTPUT_META}")
    print(f"  Total disk: ~{candidate_mb + jd_mb + 20:.0f} MB  (limit: 5 GB)")
    return ids


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("Redrob Ranker — Pre-computation Pipeline")
    print("=" * 60)

    candidates = load_and_filter_candidates(CANDIDATES_PATH)
    if not candidates:
        print("No valid candidates after filtering. Exiting.")
        sys.exit(0)

    candidate_ids = generate_and_save_embeddings(candidates)
    print(f"\nDone. {len(candidate_ids)} candidates processed successfully.")
