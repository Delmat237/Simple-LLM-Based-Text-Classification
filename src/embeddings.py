"""Calcul et sauvegarde des embeddings (à lancer sur Colab avec GPU).

    python -m src.embeddings --model minilm  --data data/train.csv
    python -m src.embeddings --model roberta --data data/train.csv

Écrit embeddings/<model>_all.npy : une ligne par tweet de load_train(), dans le même ordre.
"""
import argparse
import os

import numpy as np

from src.preprocessing import load_train

MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "roberta": "cardiffnlp/twitter-roberta-base",
}


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def encode_sentence_transformer(texts, model_name, batch_size=128):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(model_name, device=_device())
    return model.encode(list(texts), batch_size=batch_size, show_progress_bar=True,
                        convert_to_numpy=True).astype("float32")


def encode_mean_pooling(texts, model_name, batch_size=64, max_length=128, prepare=None):
    """Un vecteur par tweet = moyenne des vecteurs des mots (padding ignoré)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    dev = _device()
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(dev).eval()
    texts = [prepare(t) for t in texts] if prepare else list(texts)
    order = np.argsort([len(t) for t in texts])           # tweets de longueur voisine ensemble
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            ids = order[i:i + batch_size]
            enc = tok([texts[j] for j in ids], padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt").to(dev)
            h = model(**enc).last_hidden_state                       # (lot, mots, dim)
            mask = enc["attention_mask"].unsqueeze(-1).type_as(h)     # 1 = vrai mot, 0 = padding
            out[ids] = ((h * mask).sum(1) / mask.sum(1).clamp(min=1)).cpu().numpy()
            if (i // batch_size) % 50 == 0:
                print(f"  {i}/{len(texts)}")
    return out


def roberta_prepare(t):
    """twitter-roberta attend 'http' pour les liens et '@user' pour les mentions."""
    return t.replace("<url>", "http")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--data", default="data/train.csv")
    ap.add_argument("--out", default="embeddings")
    a = ap.parse_args()
    df = load_train(a.data)
    texts = df["text"].tolist()
    if a.model == "minilm":
        E = encode_sentence_transformer(texts, MODELS["minilm"])
    else:
        E = encode_mean_pooling(texts, MODELS["roberta"], prepare=roberta_prepare)
    os.makedirs(a.out, exist_ok=True)
    np.save(f"{a.out}/{a.model}_all.npy", E)
    print("Sauvegardé :", f"{a.out}/{a.model}_all.npy", E.shape)


if __name__ == "__main__":
    main()
