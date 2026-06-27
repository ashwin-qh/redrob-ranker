# Redrob Ranker — QuAnHack AI

Semantic ranking pipeline for **Redrob Hackathon**: rank 100K candidates against a Senior AI Engineer JD, outputting the top 100 as a CSV. Runs CPU-only in under 3 seconds.

## Team

| Name | Role | Email |
|------|------|-------|
| Ashwin Sivasankaran Kolapadath | Team Lead | i20231223.ashwin.qh@gmail.com |
| Aravind MV | Member | aravind.appu2002@gmail.com |

## Pipeline

**Offline** (`precompute.py`):
1. Filter: 211 honeypots dropped (3-tier detection) + 7,582 consulting-only profiles excluded → 92,207 remain
2. Embed: `all-MiniLM-L6-v2` (384-dim) for all candidates + JD → export `.npy` artifacts

**Online** (`rank.py`, CPU-only, ~2.67s):
1. Load pre-computed embeddings + meta
2. Score: `semantic_cosine × behavioral_multiplier + 0.05×experience + 0.05×title + 0.02×product + 0.03×location`
3. Sort with tie-breaking → top 100 → template reasoning → CSV

## Scoring formula

```
final = semantic × behavioral
        + 0.05 × experience_gaussian(7yr, σ=3)
        + 0.05 × title_match
        + 0.02 × product_company
        + 0.03 × location_bonus
```

Behavioral multiplier averages: open_to_work, response_rate, recency decay (365d), notice_period penalty, GitHub activity.

## Reproduce

### Via Docker (recommended)

```bash
docker pull ashwinsivak/redrob-ranker
docker run --rm ashwinsivak/redrob-ranker
# → outputs submission.csv inside container
```

### Via Python

```bash
pip install numpy>=1.24
python rank.py
```

### Build Docker locally

```bash
docker build -t redrob-ranker .
docker run --rm redrob-ranker
```

## Results

| Metric | Value |
|--------|-------|
| Candidates ranked | 92,207 |
| Runtime | 2.67s (112× headroom vs 300s budget) |
| Score range | 0.5623 – 0.6745 |
| Memory peak | ~1.2 GB (16 GB limit) |
| Disk usage | ~235 MB (5 GB limit) |
| Network | None |
| Deterministic | Verified (identical output across runs) |

## Project structure

```
├── rank.py                  # CPU-only ranking pipeline
├── precompute.py            # Offline filtering + embedding
├── Dockerfile               # Docker sandbox
├── submission_metadata.yaml # Team info + methodology
├── requirements.txt         # Dev dependencies
├── data/
│   ├── candidates.jsonl.gz  # Raw profiles (100K)
│   ├── candidate_embeddings.npy  # Pre-computed embeddings (135 MB)
│   ├── candidate_meta.json       # Extracted features (100 MB)
│   ├── jd_embedding.npy          # JD embedding
│   └── ...                       # Spec docs, schemas, sample data
└── quanhack_ai.csv           # Submission (top 100 candidates)
```

## Compute constraints (all met)

- ✅ ≤ 5 minutes wall-clock (2.67s)
- ✅ ≤ 16 GB RAM (~1.2 GB peak)
- ✅ CPU only — no GPU
- ✅ No network — no API calls
- ✅ ≤ 5 GB disk (~235 MB)

## Sandbox

Docker image on Docker Hub: [`ashwinsivak/redrob-ranker`](https://hub.docker.com/r/ashwinsivak/redrob-ranker)
