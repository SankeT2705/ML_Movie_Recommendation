# app.py
import streamlit as st
st.set_page_config(page_title="🎬 Movie Recommendation (type a movie)", layout="wide")

import pandas as pd
import numpy as np
import re, json, requests
from scipy import sparse
import joblib
from sklearn.metrics.pairwise import cosine_similarity
from difflib import get_close_matches

# -------------------------
# Load artifacts (cached)
# -------------------------
@st.cache_data
def load_artifacts():
    movies = pd.read_parquet("models/movies_processed.parquet")
    tfidf_matrix = sparse.load_npz("models/tfidf_matrix.npz")
    TITLES_NORM = joblib.load("models/titles_norm.pkl")   # list of normalized titles aligned with movies
    try:
        with open("models/params.json", "r") as f:
            params = json.load(f)
    except Exception:
        params = {
            "alpha": 0.85,
            "w": [0.6, 0.3, 0.1],
            "beta": [1.0, 0.8, 0.7],
            "candidate_k": 600,
            "franchise_boost": 0.35
        }
    return movies, tfidf_matrix, TITLES_NORM, params

movies, tfidf_matrix, TITLES_NORM, PARAMS = load_artifacts()

# -------------------------
# Utils (normalize & safe norm)
# -------------------------
def normalize_title(s: str) -> str:
    s = re.sub(r"\s*\(\d{4}\)\s*$", "", str(s))
    s = re.sub(r"\s+", " ", s.lower().strip())
    return s

def safe_norm(x):
    x = np.asarray(x, dtype=float)
    mn, mx = np.nanmin(x), np.nanmax(x)
    return np.zeros_like(x) if mx == mn else (x - mn) / (mx - mn + 1e-9)

def _franchise_root(title_norm: str) -> str:
    base = re.split(r"[:\-–|]", title_norm)[0].strip()
    toks = [t for t in re.split(r"\s+", base) if t not in {"the","a","an","and","of"}]
    return " ".join(toks[:3])

# -------------------------
# Poster helper (cached)
# -------------------------
@st.cache_data
def get_movie_poster(title):
    # try OMDB (public key in example), then skip if unavailable
    try:
        r = requests.get(f"https://www.omdbapi.com/?t={requests.utils.quote(title)}&apikey=564727fa", timeout=5)
        data = r.json()
        if data.get("Poster") and data["Poster"] != "N/A":
            return data["Poster"]
    except Exception:
        pass
    return None

# -------------------------
# Core recommender (copied from your working logic)
# -------------------------
def recommend_movie(title, n=10, mode="franchise"):
    alpha            = PARAMS["alpha"]
    w0, w1, w2       = PARAMS["w"]
    b0, b1, b2       = PARAMS["beta"]
    candidate_k      = PARAMS["candidate_k"]
    base_boost       = PARAMS["franchise_boost"]

    if mode == "franchise":
        franchise_boost = base_boost
        alpha = 0.88
    else:
        franchise_boost = base_boost * 0.1
        alpha = 0.75

    q = normalize_title(title)
    # TITLES_NORM expected to be list aligned with `movies['title_norm']` or equivalent
    if q not in TITLES_NORM:
        return None
    idx = TITLES_NORM.index(q)

    sims = cosine_similarity(tfidf_matrix[idx], tfidf_matrix).ravel()
    sims[idx] = -np.inf

    k = min(candidate_k, len(sims)-1)
    cand_idx = np.argpartition(-sims, k)[:k]
    cand_idx = cand_idx[np.argsort(-sims[cand_idx])]

    root = _franchise_root(TITLES_NORM[idx])
    roots_cand = np.array([_franchise_root(TITLES_NORM[i]) for i in cand_idx])
    is_same_franchise = (roots_cand == root).astype(float)
    q_tokens = set(TITLES_NORM[idx].split())
    tok_overlap = np.array([len(q_tokens.intersection(set(TITLES_NORM[i].split()))) for i in cand_idx], dtype=float)

    # popularity / priors (use your columns)
    wrp  = np.power(movies['wr_norm'].values,  b0)[cand_idx]
    popp = np.power(movies['pop_norm'].values, b1)[cand_idx]
    vcp  = np.power(movies['vc_norm'].values,  b2)[cand_idx]
    prior = w0*wrp + w1*popp + w2*vcp

    sims_c, prior_c = safe_norm(sims[cand_idx]), safe_norm(prior)
    overlap = safe_norm(tok_overlap)

    score_c = alpha * sims_c + (1 - alpha) * prior_c \
              + franchise_boost * is_same_franchise \
              + 0.10 * overlap

    top = np.argsort(-score_c)[:n]
    sel = cand_idx[top]
    out = movies.iloc[sel][['title','genres','vote_average','popularity','vote_count']].copy()
    out.insert(0, 'score', np.round(score_c[top], 4))
    out.reset_index(drop=True, inplace=True)
    return out

# -------------------------
# Streamlit UI: Single movie input using a realtime-filtering selectbox
# -------------------------
st.title("🎬 Movie-to-Movie Recommender (Type a movie)")

st.write("Start typing in the box below — the dropdown filters in real time. Select the exact movie and click Recommend.")

# Mode toggle (franchise/discovery)
mode_option = st.radio("Mode:", ["🎬 Franchise-first", "🔍 Discovery-first"], horizontal=True)
mode = "franchise" if "Franchise" in mode_option else "discovery"

# Real-time searchable selectbox (type to filter)
movie_options = movies['title'].astype(str).tolist()
selected_title = st.selectbox(
    "Start typing a movie name (click to focus):",
    options=movie_options,
    index=0
)

top_n = st.slider("Number of recommendations", 5, 20, 10)

if st.button("Recommend"):
    if not selected_title:
        st.error("Please select a movie first.")
    else:
        with st.spinner(f"Generating recommendations for '{selected_title}'..."):
            recs = recommend_movie(selected_title, n=top_n, mode=mode)
        if recs is None or recs.empty:
            st.error("Sorry — couldn't compute recommendations for the selected title.")
        else:
            st.success(f"Top {top_n} movies similar to '{selected_title}':")
            cols = st.columns(5)
            for i, (_, row) in enumerate(recs.iterrows()):
                poster = get_movie_poster(row['title'])
                with cols[i % 5]:
                    if poster:
                        st.image(poster,width="stretch")
                    st.caption(f"**{row['title']}**\n⭐ {row['vote_average']}  |  🎭 {row['genres']}")
                    if st.button(f"More like this →", key=f"more_{i}_{row['title']}"):
                        # immediate show recommendations for this clicked title
                        st.session_state['last_search'] = row['title']
                        st.experimental_rerun()

# Show "More like this" last selection
if 'last_search' in st.session_state:
    st.markdown("---")
    st.write("You asked for more like:", st.session_state['last_search'])
    if st.button("Show more for last search"):
        recs2 = recommend_movie(st.session_state['last_search'], n=top_n, mode=mode)
        if recs2 is not None:
            st.write(recs2)
