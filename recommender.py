"""
recommender.py
--------------
Core AI Recommendation Engine
Uses TF-IDF vectorization + Cosine Similarity
Pipeline: Ingestion → Scoring → Sorting → Filtering (Top-N)
"""

import csv
import math
from collections import defaultdict


# ─────────────────────────────────────────────
#  STEP 0: Load Dataset
# ─────────────────────────────────────────────

def load_dataset(filepath: str) -> list[dict]:
    """Load job roles and their skills from CSV."""
    dataset = []
    with open(filepath, newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            skills = [s.strip().lower() for s in row['skills'].split()]
            dataset.append({
                'job_role': row['job_role'],
                'skills': skills
            })
    return dataset


# ─────────────────────────────────────────────
#  STEP 1: Build Vocabulary (shared feature space)
# ─────────────────────────────────────────────

def build_vocabulary(dataset: list[dict]) -> list[str]:
    """Extract all unique skills across the dataset to form shared vocabulary."""
    vocab = set()
    for item in dataset:
        for skill in item['skills']:
            vocab.add(skill)
    return sorted(list(vocab))


# ─────────────────────────────────────────────
#  STEP 2: TF-IDF Weighting
# ─────────────────────────────────────────────

def compute_tf(skills: list[str]) -> dict[str, float]:
    """Term Frequency: count of term / total terms in document."""
    tf = defaultdict(float)
    total = len(skills)
    for skill in skills:
        tf[skill] += 1
    for skill in tf:
        tf[skill] /= total
    return dict(tf)


def compute_idf(dataset: list[dict]) -> dict[str, float]:
    """
    Inverse Document Frequency: log(N / df(t))
    Penalizes common terms, rewards specific/rare ones.
    """
    N = len(dataset)
    df = defaultdict(int)
    for item in dataset:
        unique_skills = set(item['skills'])
        for skill in unique_skills:
            df[skill] += 1

    idf = {}
    for skill, count in df.items():
        idf[skill] = math.log(N / count)
    return idf


def compute_tfidf_vector(skills: list[str], vocabulary: list[str], idf: dict[str, float]) -> list[float]:
    """
    Convert a list of skills into a TF-IDF weighted vector
    in the shared vocabulary space.
    """
    tf = compute_tf(skills)
    vector = []
    for term in vocabulary:
        tf_val = tf.get(term, 0.0)
        idf_val = idf.get(term, 0.0)
        vector.append(tf_val * idf_val)
    return vector


# ─────────────────────────────────────────────
#  STEP 3: Cosine Similarity
# ─────────────────────────────────────────────

def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """
    Cosine Similarity = (A · B) / (||A|| × ||B||)
    Magnitude-invariant: measures orientation, not size.
    Range: [0, 1] for non-negative TF-IDF vectors.
    """
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    magnitude_a = math.sqrt(sum(a ** 2 for a in vec_a))
    magnitude_b = math.sqrt(sum(b ** 2 for b in vec_b))

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0  # Cold Start: zero vector → no similarity possible

    return dot_product / (magnitude_a * magnitude_b)


# ─────────────────────────────────────────────
#  STEP 4: The 4-Step Ranking Pipeline
# ─────────────────────────────────────────────

def recommend(user_skills: list[str], dataset: list[dict], top_n: int = 5) -> list[dict]:
    """
    Full recommendation pipeline:
      1. Ingestion  – normalize and validate user input
      2. Scoring    – compute cosine similarity for each job role
      3. Sorting    – rank by score descending
      4. Filtering  – return Top-N results

    Args:
        user_skills: List of skills/interests provided by user (min 3)
        dataset:     Loaded job-role dataset
        top_n:       Number of recommendations to return

    Returns:
        List of dicts with job_role, score, matched_skills, description
    """

    # ── 1. INGESTION ──────────────────────────────
    if len(user_skills) < 3:
        raise ValueError("Minimum 3 skills required for accurate matching.")

    normalized_user_skills = [s.strip().lower() for s in user_skills if s.strip()]

    # Build shared vocabulary and IDF from full dataset
    vocabulary = build_vocabulary(dataset)
    idf = compute_idf(dataset)

    # Build TF-IDF vector for the user profile
    user_vector = compute_tfidf_vector(normalized_user_skills, vocabulary, idf)

    # ── 2. SCORING ────────────────────────────────
    scored_results = []
    for item in dataset:
        item_vector = compute_tfidf_vector(item['skills'], vocabulary, idf)
        score = cosine_similarity(user_vector, item_vector)

        # Find matched skills for display
        matched = [s for s in normalized_user_skills if s in item['skills']]

        scored_results.append({
            'job_role': item['job_role'],
            'score': round(score, 4),
            'match_percent': round(score * 100, 1),
            'matched_skills': matched,
            'total_role_skills': len(set(item['skills'])),
            'all_role_skills': item['skills']
        })

    # ── 3. SORTING ────────────────────────────────
    scored_results.sort(key=lambda x: x['score'], reverse=True)

    # ── 4. FILTERING ─────────────────────────────
    return scored_results[:top_n]


# ─────────────────────────────────────────────
#  Standalone CLI Test
# ─────────────────────────────────────────────

if __name__ == '__main__':
    print("=" * 60)
    print("  Tech Stack Recommender — CLI Mode")
    print("=" * 60)

    dataset = load_dataset('raw_skills.csv')
    print(f"  Loaded {len(dataset)} job roles from dataset.\n")

    # Example user profile
    user_input = ['python', 'machine-learning', 'tensorflow', 'deep-learning', 'sql']
    print(f"  User Skills: {user_input}\n")

    results = recommend(user_input, dataset, top_n=5)

    print("  TOP RECOMMENDATIONS:")
    print("-" * 60)
    for i, r in enumerate(results, 1):
        print(f"  {i}. {r['job_role']}")
        print(f"     Match Score : {r['match_percent']}%")
        print(f"     Matched Tags: {', '.join(r['matched_skills']) or 'None'}")
        print()
