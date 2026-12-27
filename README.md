# Content-Based Movie Recommendation System (`movie-recommendation`)

A Python NLP content-based movie recommendation system (`movierecomendation.py` & `app.py`) that preprocesses movie metadata with stemming, computes pairwise cosine similarity vectors, and serves top-N similar movie recommendations.


## Real-World Application & Why It Exists

Streaming catalogs overwhelm users with thousands of titles when they just want films similar in genre, cast, and theme to a favorite movie.

- **Problem solved**: Recommends relevant titles from metadata similarity without requiring user watch history (solving cold-start recommendations).

---

## Architecture

![Architecture](docs/architecture.svg)

---

## Setup & Usage

```bash
git clone https://github.com/Royson-salis-18/movie-recommendation.git
cd movie-recommendation
pip install pandas numpy scikit-learn nltk streamlit
python3 movierecomendation.py
```
