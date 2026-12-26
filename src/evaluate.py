"""Évaluation commune : une ligne par expérience dans results/results.csv."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix, f1_score)

from src.preprocessing import CLASS_IDS, CLASS_NAMES

KEY = ["representation", "modele", "metadonnees"]


def evaluer(representation, modele, metadonnees, y_true, y_pred, cv_mean=np.nan, cv_std=np.nan,
            params="", results_path="results/results.csv", fig_dir="results/figures",
            verbose=True):
    f1m = f1_score(y_true, y_pred, average="macro")
    row = {"representation": representation, "modele": modele, "metadonnees": metadonnees,
           "F1_macro": round(f1m, 4), "accuracy": round(accuracy_score(y_true, y_pred), 4),
           "F1_CV": round(cv_mean, 4), "ecart_type_CV": round(cv_std, 4),
           "parametres": str(params)}
    for c, name in zip(CLASS_IDS, CLASS_NAMES):          # F1 par classe
        row[f"F1_{name}"] = round(f1_score(y_true, y_pred, labels=[c], average=None)[0], 4)

    os.makedirs(os.path.dirname(results_path) or ".", exist_ok=True)
    old = pd.read_csv(results_path) if os.path.exists(results_path) else pd.DataFrame()
    if len(old):                                          # relancer une expérience la remplace
        keep = ~np.logical_and.reduce([old[k] == row[k] for k in KEY])
        old = old[keep]
    pd.concat([old, pd.DataFrame([row])], ignore_index=True).to_csv(results_path, index=False)

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_IDS)    # lignes = vrai, colonnes = prédit
    if fig_dir:
        os.makedirs(fig_dir, exist_ok=True)
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"{representation} + {modele} ({'avec' if metadonnees else 'sans'} méta)", fontsize=9)
        fig.tight_layout()
        fig.savefig(f"{fig_dir}/cm_{representation}_{modele}_{'meta' if metadonnees else 'texte'}.png", dpi=120)
        plt.close(fig)
    if verbose:
        print(f"[{representation} | {modele} | meta={metadonnees}] "
              f"F1 macro={row['F1_macro']}  acc={row['accuracy']}")
        print(classification_report(y_true, y_pred, labels=CLASS_IDS, target_names=CLASS_NAMES, digits=3))
    return row
