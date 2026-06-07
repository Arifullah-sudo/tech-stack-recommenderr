# Tech Stack Recommender — DecodeLabs Project 3

A content-based AI recommendation system built from scratch using:
- **TF-IDF Vectorization** — transforms skills into weighted numerical vectors
- **Cosine Similarity** — measures angular alignment between user profile and job roles
- **4-Step Pipeline** — Ingestion → Scoring → Sorting → Filtering (Top-N)
- **Zero external ML libraries** — pure Python math, no scikit-learn

---

## Project Structure

```
tech-stack-recommender/
│
├── recommender.py        ← Core AI engine (TF-IDF + Cosine Similarity)
├── app.py                ← Flask web server + REST API
├── raw_skills.csv        ← Dataset: 26 job roles × their required skills
├── requirements.txt      ← Python dependencies (only Flask)
├── README.md             ← This file
│
└── templates/
    └── index.html        ← Full-featured frontend UI
```

---

## Setup & Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the web app
```bash
python app.py
```

### 3. Open browser
```
http://127.0.0.1:5000
```

---

## How It Works

### Step 1 — Ingestion
User provides at least 3 skills (e.g. `python`, `deep-learning`, `sql`).
These are normalized and form the **user profile vector**.

### Step 2 — Scoring
For each of the 26 job roles in `raw_skills.csv`:
- Build a **TF-IDF weighted vector** in the shared vocabulary space
- Compute **Cosine Similarity** against the user vector
- Store the score

**TF formula:** `TF(t, d) = count(t in d) / total_terms(d)`

**IDF formula:** `IDF(t) = log(N / df(t))`  
*(penalizes generic skills, rewards specific ones)*

**Cosine Similarity:** `cos(θ) = (A · B) / (||A|| × ||B||)`  
*(magnitude-invariant — only orientation matters)*

### Step 3 — Sorting
All scored roles sorted in **descending order** by cosine similarity score.

### Step 4 — Filtering
Returns **Top-N** results (default: 5) to prevent choice overload.

---

## API Endpoint

**POST** `/api/recommend`

```json
Request:
{
  "skills": ["python", "machine-learning", "tensorflow"],
  "top_n": 5
}

Response:
{
  "recommendations": [
    {
      "job_role": "Machine Learning Engineer",
      "score": 0.8734,
      "match_percent": 87.3,
      "matched_skills": ["python", "tensorflow", "machine-learning"],
      "total_role_skills": 12
    },
    ...
  ],
  "user_skills": ["python", "machine-learning", "tensorflow"],
  "total_roles_analyzed": 26
}
```

---

## CLI Mode (without Flask)

```bash
python recommender.py
```

Edit the `user_input` list at the bottom of `recommender.py` to test different skill profiles.

---

## Dataset

`raw_skills.csv` contains 26 job roles covering:
- Data Science / ML / AI
- Software Engineering (Frontend, Backend, Full Stack)
- Cloud / DevOps / SRE
- Cybersecurity, Blockchain, AR/VR
- Mobile, Game, Embedded Systems
- And more...

Each role has a curated list of skills that form its feature set in the recommendation engine.

---

*DecodeLabs · Batch 2026 · Project 3: AI Recommendation Logic*
