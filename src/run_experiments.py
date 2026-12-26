"""Lance les 6 expériences d'une représentation (3 classifieurs x avec/sans métadonnées).

    python -m src.run_experiments --repr tfidf
    python -m src.run_experiments --repr minilm
    python -m src.run_experiments --repr roberta
    (ajouter --quick pour un essai rapide)
"""
import argparse

import numpy as np
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from src.evaluate import evaluer
from src.features import build_frame, make_preprocessor
from src.models import get_models
from src.preprocessing import SEED, load_train, split_indices


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repr", choices=["tfidf", "minilm", "roberta"], required=True)
    ap.add_argument("--data", default="data/train.csv")
    ap.add_argument("--emb-dir", default="embeddings")
    ap.add_argument("--results", default="results/results.csv")
    ap.add_argument("--fig-dir", default="results/figures")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--class-weight", default=None, choices=[None, "balanced"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    df = load_train(a.data)
    tr, va = split_indices(df)
    E = None
    if a.repr != "tfidf":
        E = np.load(f"{a.emb_dir}/{a.repr}_all.npy")
        assert len(E) == len(df), "embeddings non alignés avec load_train() : recalculez-les"
    Xtr, emb_cols = build_frame(df, tr, a.repr, E)
    Xva, _ = build_frame(df, va, a.repr, E)
    ytr, yva = df["y"].to_numpy()[tr], df["y"].to_numpy()[va]
    print(f"train={len(tr)}  val={len(va)}  représentation={a.repr}")

    evaluer("constant", "toujours neutre", False, yva, np.zeros_like(yva),
            results_path=a.results, fig_dir=None, verbose=False)      # plancher de référence

    cv = StratifiedKFold(n_splits=a.folds, shuffle=True, random_state=SEED)
    for use_meta in (False, True):
        for nom, (clf, grille) in get_models(a.quick, a.class_weight).items():
            pipe = Pipeline([("prep", make_preprocessor(a.repr, use_meta, emb_cols)), ("clf", clf)])
            gs = GridSearchCV(pipe, grille, scoring="f1_macro", cv=cv, n_jobs=a.n_jobs)
            gs.fit(Xtr, ytr)
            i = gs.best_index_
            evaluer(a.repr, nom, use_meta, yva, gs.predict(Xva),
                    cv_mean=gs.cv_results_["mean_test_score"][i],
                    cv_std=gs.cv_results_["std_test_score"][i],
                    params=gs.best_params_, results_path=a.results, fig_dir=a.fig_dir)


if __name__ == "__main__":
    main()
