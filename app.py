"""
app.py
------
Flask Web Server for Tech Stack Recommender
Serves the UI and exposes the recommendation API endpoint.
"""

from flask import Flask, request, jsonify, render_template
from recommender import load_dataset, recommend
import os

app = Flask(__name__)

# Load dataset once at startup
DATASET_PATH = os.path.join(os.path.dirname(__file__), 'raw_skills.csv')
dataset = load_dataset(DATASET_PATH)

print(f"[INFO] Loaded {len(dataset)} job roles from '{DATASET_PATH}'")


@app.route('/')
def index():
    """Serve the main UI page."""
    return render_template('index.html')


@app.route('/api/recommend', methods=['POST'])
def api_recommend():
    """
    POST /api/recommend
    Body: { "skills": ["Python", "SQL", "Machine Learning"], "top_n": 5 }
    Returns: { "recommendations": [...], "user_skills": [...] }
    """
    data = request.get_json()

    if not data or 'skills' not in data:
        return jsonify({'error': 'Missing "skills" in request body.'}), 400

    user_skills = data.get('skills', [])
    top_n = int(data.get('top_n', 5))

    # Validate
    cleaned_skills = [s.strip() for s in user_skills if s.strip()]
    if len(cleaned_skills) < 3:
        return jsonify({'error': 'Please provide at least 3 skills for accurate recommendations.'}), 400

    try:
        results = recommend(cleaned_skills, dataset, top_n=top_n)
        return jsonify({
            'recommendations': results,
            'user_skills': cleaned_skills,
            'total_roles_analyzed': len(dataset)
        })
    except ValueError as e:
        return jsonify({'error': str(e)}), 400
    except Exception as e:
        return jsonify({'error': f'Internal error: {str(e)}'}), 500


@app.route('/api/skills-list')
def skills_list():
    """Return all known skills from the dataset for autocomplete."""
    from recommender import build_vocabulary
    vocab = build_vocabulary(dataset)
    return jsonify({'skills': sorted(vocab)})


if __name__ == '__main__':
    print("\n  Tech Stack Recommender — Web Server")
    print("  ─────────────────────────────────────")
    print("  Running at: http://127.0.0.1:5000\n")
    app.run(debug=True, port=5000)
