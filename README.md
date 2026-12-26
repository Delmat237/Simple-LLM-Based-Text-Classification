# Projet 3 – Analyse de sentiment de tweets : embeddings LLM contre méthode classique

Projet du cours **MI201 – Apprentissage automatique** (ENSTA), encadré par Gianni Franchi.
Travail en groupe de 3.

## 1. Objectif

Classer des tweets en trois sentiments (**négatif, neutre, positif**) et comparer :

- des **embeddings de modèles de langue pré-entraînés** (LLM) servant d'extracteurs de caractéristiques (`all-MiniLM-L6-v2`, `twitter-roberta-base`),
- une **méthode classique** sans embedding (TF-IDF sur mots et bigrammes),

avec les mêmes classifieurs (régression logistique, SVM, forêt aléatoire) et le même protocole d'évaluation. On mesure aussi l'apport des **métadonnées** (pays, âge, heure du tweet) par une expérience d'ablation (avec / sans).

Questions auxquelles le projet répond :

1. Les embeddings LLM améliorent-ils les performances par rapport à TF-IDF ?
2. Un modèle spécialisé tweets (twitter-roberta) fait-il mieux qu'un modèle généraliste (MiniLM) ?
3. Les métadonnées apportent-elles de l'information en plus du texte ?
4. Quelles classes sont confondues (en particulier la classe neutre) ?

## 2. Données

Jeu de données Kaggle : [`abhi8923shriv/sentiment-analysis-dataset`](https://www.kaggle.com/datasets/abhi8923shriv/sentiment-analysis-dataset).

| Fichier | Lignes | Remarque |
|---|---|---|
| `train.csv` | 27 481 (27 480 après nettoyage) | encodage `latin-1`, contient `selected_text` |
| `test.csv` | 4 815 | sans `selected_text` |

Colonnes : `textID`, `text`, `selected_text`, `sentiment`, `Time of Tweet`, `Age of User`, `Country`, `Population -2020`, `Land Area (Km²)`, `Density (P/Km²)`.

Répartition des classes (train) : neutre 40,5 %, positif 31,2 %, négatif 28,3 %. Le déséquilibre est **modéré** (rapport de 1,4 entre la plus grande et la plus petite classe), et le découpage stratifié conserve ces proportions.

Choix de données :

- **`selected_text` n'est jamais utilisée comme entrée** : elle est liée à l'étiquette (fuite d'information) et absente de `test.csv`.
- `Population`, `Land Area` et `Density` sont des fonctions du pays : elles sont **écartées** (redondantes avec `Country`).
- Métadonnées utilisées dans la variante « avec métadonnées » : `Time of Tweet`, `Age of User`, `Country` (encodage one-hot).

Les données ne sont **pas versionnées** dans le dépôt (voir `.gitignore`).

### Constats de l'exploration (`notebooks/ML_PROJECT.ipynb`)

- `Time of Tweet` et `Age of User` : proportions de classes pratiquement identiques d'une catégorie à l'autre.
- `Country` : des écarts apparaissent, mais avec environ 113 tweets d'entraînement par pays, ils restent compatibles avec le simple hasard d'échantillonnage (erreur type d'environ 4 points).
- Le signal est dans le texte (mots les plus fréquents des tweets négatifs : *miss, sad, sorry, bad…*).

## 3. Pipeline

![alt text](rapport/pipeline_projet3_sentiment.png)

**18 expériences** : 3 représentations × 3 classifieurs × 2 variantes (avec / sans métadonnées).

## 4. Protocole commun

- Même découpage : `train_test_split(..., test_size=0.2, stratify=y, random_state=42)` (21 984 tweets d'entraînement, 5 496 de validation).
- Même nettoyage du texte et mêmes étiquettes : `negative = -1`, `neutral = 0`, `positive = 1`.
- **Tout ce qui s'apprend (vocabulaire TF-IDF, `StandardScaler`, `OneHotEncoder`) est ajusté sur le train uniquement.** Ces transformations sont placées dans un `Pipeline` : elles sont ré-ajustées dans chaque pli de la validation croisée, sans fuite d'information.
- Même réglage pour tous les classifieurs : `GridSearchCV`, `StratifiedKFold(5, shuffle=True, random_state=42)`, `scoring="f1_macro"`.
- Grilles : `C ∈ {0,1 ; 1 ; 10}` (régression logistique et SVM), `max_depth ∈ {None ; 30}` (forêt, 200 arbres). Pour la forêt sur TF-IDF, le vocabulaire est limité à 20 000 colonnes (temps de calcul).
- Les embeddings sont calculés **une seule fois** et sauvegardés (`E_minilm.npy`, `E_roberta.npy`), dans l'ordre des lignes de `df`.
- Le jeu de validation n'intervient jamais dans le choix des hyperparamètres : seul le train, découpé en plis, sert à les régler.

### Métriques

| Métrique | Rôle |
|---|---|
| **F1 macro** | métrique principale (poids égal pour les 3 classes) |
| Accuracy | secondaire, à comparer au plancher « toujours neutre » (0,4045) |
| Précision, rappel, F1 par classe | identifier la classe la plus faible |
| Matrice de confusion | lignes = classe réelle, colonnes = classe prédite |
| F1 en validation croisée ± écart-type | choisir les hyperparamètres et juger si un écart est significatif |

## 5. Structure du dépôt

```
projet3/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── ML_PROJECT.ipynb   notebook de travail : nettoyage, exploration, 18 expériences (source des résultats ci-dessous)
├── src/                   version modulaire du même protocole (voir remarque ci-dessous)
│   ├── preprocessing.py   clean_text, split, label_map
│   ├── features.py        TF-IDF, encodage des métadonnées, concaténation
│   ├── models.py          classifieurs et grilles d'hyperparamètres
│   ├── evaluate.py        fonction evaluer() commune
│   ├── embeddings.py      calcul des embeddings (GPU)
│   └── run_experiments.py lance les 6 expériences d'une représentation
├── results/
│   ├── results.csv        les 18 expériences + le plancher
│   └── figures/           comparaison.png, matrices_confusion_tfidf_vs_roberta.png
├── data/                  train.csv, test.csv (non versionnés)
├── embeddings/            (non versionnés)
└── rapport/
```

**Remarque.** Les résultats de ce README proviennent du **notebook** `ML_PROJECT.ipynb`. Le dossier `src/` en est une version modulaire du même protocole ; il a été testé sur des données synthétiques, mais **pas encore relancé sur les vrais tweets**. Pour l'utiliser avec les embeddings du notebook, renommer `E_minilm.npy` et `E_roberta.npy` en `embeddings/minilm_all.npy` et `embeddings/roberta_all.npy`.

## 6. Installation et exécution

Le code est prévu pour **Google Colab** (GPU nécessaire pour calculer les embeddings).

```
!pip install -q sentence-transformers kagglehub
```

Sur Colab, ne pas lancer `pip install -r requirements.txt` : cela peut remplacer le `torch` préinstallé. Le fichier `requirements.txt` sert pour une installation locale.

Chargement des données :

```python
import kagglehub
path = kagglehub.dataset_download("abhi8923shriv/sentiment-analysis-dataset")
```

Ordre d'exécution du notebook : chargement et nettoyage → découpage → exploration → baseline TF-IDF → calcul des embeddings → `lancer("tfidf")`, `lancer("minilm", E_minilm)`, `lancer("roberta", E_roberta)` → tableau de comparaison.

**Ne jamais publier de clé d'API.** Le fichier `kaggle.json` ne doit pas figurer dans le dépôt.

Remarques sur les embeddings :

- `all-MiniLM-L6-v2` s'utilise avec `SentenceTransformer(...).encode(textes)` (384 dimensions).
- `twitter-roberta-base` est un modèle de langue : le vecteur d'un tweet est la **moyenne des vecteurs de ses mots** (padding ignoré, 768 dimensions). Ce modèle attend les mentions sous la forme `@user` et les liens sous la forme `http`.
- Aucun modèle déjà affiné sur le sentiment n'est utilisé, pour ne pas fausser la comparaison.

## 7. Résultats

Jeu de validation : 5 496 tweets. Plancher « toujours neutre » : **F1 macro 0,192, accuracy 0,4045**. Données complètes dans `results/results.csv`.

![Comparaison des 18 expériences](results/figures/comparaison.png)

### Tableau des 18 expériences

`F1 CV` : F1 macro moyen ± écart-type sur les 5 plis du train (sert à choisir les hyperparamètres). `F1 macro` et `Accuracy` : évaluation sur la validation.

| Représentation | Classifieur | Métadonnées | F1 macro | Accuracy | F1 CV ± écart-type | Meilleur paramètre |
|---|---|---|---|---|---|---|
| TF-IDF | Régression logistique | non | 0,6778 | 0,6761 | 0,6852 ± 0,0069 | C = 1 |
| TF-IDF | Régression logistique | oui | 0,6737 | 0,6716 | 0,6773 ± 0,0070 | C = 1 |
| TF-IDF | SVM | non | 0,6778 | 0,6770 | 0,6833 ± 0,0076 | C = 0,1 |
| TF-IDF | SVM | oui | 0,6731 | 0,6721 | 0,6748 ± 0,0070 | C = 0,1 |
| TF-IDF | Forêt aléatoire | non | 0,6769 | 0,6803 | 0,6695 ± 0,0115 | profondeur illimitée |
| TF-IDF | Forêt aléatoire | oui | 0,6749 | 0,6785 | 0,6687 ± 0,0114 | profondeur illimitée |
| MiniLM | Régression logistique | non | 0,6880 | 0,6836 | 0,6882 ± 0,0061 | C = 10 |
| MiniLM | Régression logistique | oui | 0,6826 | 0,6781 | 0,6854 ± 0,0066 | C = 0,1 |
| MiniLM | SVM | non | 0,6895 | 0,6856 | 0,6873 ± 0,0076 | C = 1 |
| MiniLM | SVM | oui | 0,6833 | 0,6794 | 0,6837 ± 0,0085 | C = 0,1 |
| MiniLM | Forêt aléatoire | non | 0,6056 | 0,6181 | 0,5976 ± 0,0067 | profondeur 30 |
| MiniLM | Forêt aléatoire | oui | 0,6000 | 0,6126 | 0,5994 ± 0,0072 | profondeur 30 |
| twitter-roberta | Régression logistique | non | 0,7147 | 0,7107 | 0,7100 ± 0,0051 | C = 0,1 |
| twitter-roberta | Régression logistique | oui | 0,7106 | 0,7069 | 0,7079 ± 0,0046 | C = 0,1 |
| twitter-roberta | **SVM** | **non** | **0,7155** | **0,7120** | **0,7133 ± 0,0055** | C = 0,1 |
| twitter-roberta | SVM | oui | 0,7114 | 0,7080 | 0,7082 ± 0,0070 | C = 0,1 |
| twitter-roberta | Forêt aléatoire | non | 0,6323 | 0,6377 | 0,6236 ± 0,0060 | profondeur 30 |
| twitter-roberta | Forêt aléatoire | oui | 0,6266 | 0,6336 | 0,6261 ± 0,0062 | profondeur 30 |

### Conclusions

1. **twitter-roberta améliore nettement la classification** : F1 macro 0,7155 (SVM, texte seul) contre 0,6778 pour la meilleure baseline TF-IDF, soit +3,8 points en validation et +2,8 points en validation croisée (environ 4 à 5 écarts-types).
2. **MiniLM ne se distingue pas de TF-IDF** : +1,0 à +1,2 point en validation, mais seulement +0,2 à +0,3 point en validation croisée pour un écart-type de 0,7 point.
3. **twitter-roberta dépasse MiniLM** d'environ 2,6 points, avec les deux méthodes d'évaluation. Cet écart peut tenir à plusieurs causes qui ne sont pas isolées ici : entraînement sur des tweets, dimension de l'embedding (768 contre 384), taille du modèle, méthode de calcul du vecteur.
4. **Les classifieurs linéaires (régression logistique, SVM) sont équivalents** : l'écart est inférieur à l'écart-type de la validation croisée.
5. **La forêt aléatoire est nettement moins bonne sur les embeddings** (F1 macro 0,61 et 0,63) alors qu'elle égale les modèles linéaires sur TF-IDF : le meilleur classifieur dépend de la représentation.
6. **Les métadonnées n'améliorent aucune expérience.** Pour les 6 modèles linéaires, le score est plus bas avec métadonnées, de 0,2 à 0,9 point en validation croisée comme en validation. Pour la forêt, l'effet est nul. Elles ne sont donc pas utiles pour cette tâche.

### Analyse des erreurs : TF-IDF + régression logistique contre twitter-roberta + SVM

![Matrices de confusion](results/figures/matrices_confusion_tfidf_vs_roberta.png)

| | TF-IDF + LogReg | roberta + SVM |
|---|---|---|
| Tweets bien classés / erreurs | 3 716 / 1 780 | 3 913 / 1 583 |
| F1 négatif | 0,648 | 0,715 |
| F1 neutre | 0,661 | 0,680 |
| F1 positif | 0,725 | 0,751 |
| Rappel négatif / neutre / positif | 0,601 / 0,727 / 0,678 | 0,719 / 0,688 / 0,737 |
| Précision négatif / neutre / positif | 0,702 / 0,605 / 0,780 | 0,712 / 0,673 / 0,765 |
| Nombre de prédictions « neutre » (réel : 2 223) | 2 671 | 2 271 |

- TF-IDF **penche vers « neutre »** : il range dans cette classe de nombreux tweets négatifs ou positifs. Twitter-roberta corrige en grande partie ce biais (le nombre de prédictions « neutre » est presque égal au nombre réel), avec le gain le plus fort sur la classe négative, au prix d'un rappel légèrement plus bas pour le neutre.
- Les confusions impliquant le neutre représentent **93 % des erreurs de TF-IDF** (1 660 sur 1 780) et **91 % de celles de roberta** (1 436 sur 1 583). Les inversions négatif/positif sont rares (120 pour TF-IDF, 147 pour roberta).

### Limites

- Les scores de validation reposent sur un seul découpage de 5 496 tweets : la précision est d'environ ±1 point. Les écarts inférieurs à 1 point ne sont pas interprétables.
- Le meilleur `C` de twitter-roberta est `0,1`, **la valeur la plus petite de la grille** : un `C` encore plus petit pourrait légèrement améliorer ce modèle (grille à étendre).
- Les hypothèses sur les causes (ambiguïté de la frontière « neutre », rôle du pré-entraînement sur tweets) ne sont pas encore testées : l'analyse qualitative des tweets mal classés reste à faire.
- `class_weight="balanced"`, le test de significativité (bootstrap apparié) et l'évaluation finale sur `test.csv` ne sont pas encore réalisés.


## 8. Calendrier

| Période | Objectif | État |
|---|---|---|
| 26 déc. – 2 janv. | Baseline TF-IDF, premiers résultats, lancement des embeddings | **fait** (18 expériences terminées le 26 déc.) |
| 3 – 5 janv. | Pause (examen du 5 janvier) | |
| 6 – 12 janv. | Analyse d'erreurs, grille de `C` élargie, `class_weight`, bootstrap | à faire |
| 13 – 19 janv. | Évaluation finale sur `test.csv`, figures, conclusions | à faire |
| 20 – 24 janv. | Rapport, nettoyage, exécution complète de bout en bout | à faire |
| 25 janv. | Relecture, marge de sécurité | |
| **26 janv.** | **Rendu** | |

## 9. Références

- Page du cours : <https://ensta-mi201.github.io/>
- Jeu de données : `abhi8923shriv/sentiment-analysis-dataset` (Kaggle)
- Modèles : `sentence-transformers/all-MiniLM-L6-v2` et `cardiffnlp/twitter-roberta-base` (Hugging Face)
- Références bibliographiques (Sentence-BERT, TweetEval) à compléter avec les citations exactes avant le rapport.
