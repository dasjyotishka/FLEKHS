"""
Semantic similarity of names with a small open-source embedding model
(sentence-transformers/all-MiniLM-L6-v2, about 90 MB, runs on the CPU).
If the model cannot be loaded, a plain string similarity is used instead,
and MODEL_LABEL says so.
"""
import difflib
import os
import re

import numpy as np

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

_model = None
_embeddings = {}


def words(name):
    """'managingOrganization' -> 'managing organization', 'subject_id' -> 'subject id'."""
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name or "")
    return " ".join(re.split(r"[\s_\-.]+", name.lower())).strip()


def _load():
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(MODEL_NAME)
        except Exception:
            _model = False          # fall back to string similarity
    return _model


def model_label():
    return MODEL_NAME if _load() else "string similarity (embedding model unavailable)"


def similarity_matrix(texts):
    """Cosine similarity between every pair of `texts` (already passed through `words`)."""
    texts = list(texts)
    model = _load()
    if not model:
        return np.array([[1.0 if a == b else difflib.SequenceMatcher(None, a, b).ratio()
                          for b in texts] for a in texts])
    new = [t for t in dict.fromkeys(texts) if t not in _embeddings]
    if new:
        for t, e in zip(new, model.encode(new, normalize_embeddings=True)):
            _embeddings[t] = e
    vecs = np.array([_embeddings[t] for t in texts])
    sim = vecs @ vecs.T
    same = np.array(texts)[:, None] == np.array(texts)[None, :]
    return np.where(same, 1.0, sim)
