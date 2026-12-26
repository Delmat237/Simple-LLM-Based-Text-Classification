"""Représentations (TF-IDF / embeddings) et métadonnées.

Tout ce qui s'apprend (vocabulaire, moyenne/écart-type, catégories) est dans un
ColumnTransformer placé DANS le Pipeline : il est donc ajusté sur le train seul,
et à l'intérieur de chaque pli de la validation croisée (pas de fuite d'information).
"""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import META_COLS


def build_frame(df, idx, representation, E=None):
    """Construit le tableau d'entrée pour les lignes `idx`.

    - tfidf : colonnes text + métadonnées
    - embeddings : colonnes e0..e(d-1) + métadonnées (E = matrice alignée sur df)
    Renvoie (X, noms des colonnes d'embedding ou None).
    """
    base = df.loc[idx, META_COLS].reset_index(drop=True)
    if representation == "tfidf":
        base.insert(0, "text", df.loc[idx, "text"].to_numpy())
        return base, None
    emb_cols = [f"e{i}" for i in range(E.shape[1])]
    emb = pd.DataFrame(E[idx], columns=emb_cols)
    return pd.concat([base, emb], axis=1), emb_cols


def make_preprocessor(representation, use_meta, emb_cols=None):
    steps = []
    if representation == "tfidf":
        steps.append(("txt", TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, sublinear_tf=True,
            token_pattern=r"(?u)\b\w[\w']*\b"), "text"))
    else:
        steps.append(("emb", StandardScaler(), emb_cols))
    if use_meta:
        steps.append(("meta", OneHotEncoder(handle_unknown="ignore"), META_COLS))
    return ColumnTransformer(steps)
