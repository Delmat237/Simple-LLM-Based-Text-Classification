"""Chargement, nettoyage et découpage des données (commun à toute l'équipe)."""
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
LABEL_MAP = {"negative": -1, "neutral": 0, "positive": 1}
CLASS_NAMES = ["negative", "neutral", "positive"]      # ordre trié de -1, 0, 1
CLASS_IDS = [-1, 0, 1]
META_COLS = ["Time of Tweet", "Age of User", "Country"]

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_MENTION = re.compile(r"@\w+")
_SPACES = re.compile(r"\s+")


def clean_text(s):
    """Nettoyage minimal : apostrophe, URL, mentions, espaces."""
    s = str(s).replace("`", "'")        # le jeu de données écrit l'apostrophe avec un backtick
    s = _URL.sub("<url>", s)
    s = _MENTION.sub("@user", s)
    return _SPACES.sub(" ", s).strip()


def load_train(path):
    """Lit train.csv, nettoie, ajoute la colonne y (-1, 0, 1).

    IMPORTANT : toujours passer par cette fonction (calcul des embeddings compris),
    pour que l'ordre des lignes soit identique chez tout le monde.
    """
    df = pd.read_csv(path, encoding="latin-1")
    df = df.dropna(subset=["text", "sentiment"])
    df["text"] = df["text"].map(clean_text)
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    df[META_COLS] = df[META_COLS].fillna("inconnu").astype(str)
    df["y"] = df["sentiment"].map(LABEL_MAP)
    return df


def split_indices(df, test_size=0.2):
    """Découpage stratifié 80/20 : renvoie les indices (train, validation)."""
    idx = np.arange(len(df))
    return train_test_split(idx, test_size=test_size, stratify=df["y"], random_state=SEED)
