"""Classifieurs et grilles d'hyperparamètres (identiques pour toutes les représentations)."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.preprocessing import SEED


def get_models(quick=False, class_weight=None):
    """Dictionnaire nom -> (classifieur, grille). `quick=True` : version rapide pour tester."""
    c_grid = [1] if quick else [0.1, 1, 10]
    depth = [None] if quick else [None, 30]
    return {
        "LogReg": (LogisticRegression(max_iter=2000, class_weight=class_weight),
                   {"clf__C": c_grid}),
        "SVM": (LinearSVC(max_iter=5000, class_weight=class_weight),
                {"clf__C": c_grid}),
        "RandomForest": (RandomForestClassifier(n_estimators=50 if quick else 200, n_jobs=1,
                                                random_state=SEED, class_weight=class_weight),
                         {"clf__max_depth": depth}),
    }
