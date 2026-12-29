# Projet 3 – Analyse de sentiment de tweets : embeddings LLM contre méthode classique
 
Projet du cours **MI201 – Apprentissage automatique** (ENSTA), encadré par Gianni Franchi.
Travail en groupe de 3.
 
## 1. Objectif
 
Classer des tweets en trois sentiments (**négatif, neutre, positif**) et comparer :
 
- des **embeddings de modèles de langue pré-entraînés** (LLM) servant d'extracteurs de caractéristiques (`all-MiniLM-L6-v2`, `twitter-roberta-base`), plus une quatrième représentation, `twitter-roberta-base-sentiment-latest`, déjà affinée sur le sentiment (comparaison de contrôle),
- une **méthode classique** sans embedding (TF-IDF sur mots et bigrammes),
 
avec les mêmes classifieurs (régression logistique, SVM, forêt aléatoire) et le même protocole d'évaluation. On mesure aussi l'apport des **métadonnées** (pays, âge, heure du tweet) par une expérience d'ablation (avec / sans).
 
Questions auxquelles le projet répond :
 
1. Les embeddings LLM améliorent-ils les performances par rapport à TF-IDF ?
2. Un modèle spécialisé tweets (twitter-roberta) fait-il mieux qu'un modèle généraliste (MiniLM) ?
3. Les métadonnées apportent-elles de l'information en plus du texte ?
4. Quelles classes sont confondues (en particulier la classe neutre) ?
5. Un modèle déjà affiné sur le sentiment apporte-t-il plus qu'un modèle seulement pré-entraîné ?
 
## 2. Données
 
Jeu de données Kaggle : [`abhi8923shriv/sentiment-analysis-dataset`](https://www.kaggle.com/datasets/abhi8923shriv/sentiment-analysis-dataset).
 
| Fichier | Lignes | Remarque |
|---|---|---|
| `train.csv` | 27 481 (27 480 après nettoyage) | encodage `latin-1`, contient `selected_text` |
| `test.csv` | 4 815 (3 534 après suppression de 1 281 lignes sans texte) | avec `sentiment`, sans `selected_text` |
 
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
 
**18 expériences principales** : 3 représentations × 3 classifieurs × 2 variantes (avec / sans métadonnées). Une **quatrième représentation** (`twitter-roberta-base-sentiment-latest`, 768 dimensions) a été ajoutée après la figure ci-dessus : 5 expériences supplémentaires (la forêt avec métadonnées n'a pas été lancée).
 
## 4. Protocole commun
 
- Même découpage : `train_test_split(..., test_size=0.2, stratify=y, random_state=42)` (21 984 tweets d'entraînement, 5 496 de validation).
- Même nettoyage du texte et mêmes étiquettes : `negative = -1`, `neutral = 0`, `positive = 1`.
- **Tout ce qui s'apprend (vocabulaire TF-IDF, `StandardScaler`, `OneHotEncoder`) est ajusté sur le train uniquement.** Ces transformations sont placées dans un `Pipeline` : elles sont ré-ajustées dans chaque pli de la validation croisée, sans fuite d'information.
- Même réglage pour tous les classifieurs : `GridSearchCV`, `StratifiedKFold(5, shuffle=True, random_state=42)`, `scoring="f1_macro"`.
- Grilles : `C ∈ {0,1 ; 1 ; 10}` (régression logistique et SVM), `max_depth ∈ {None ; 30}` (forêt, 200 arbres). Pour la forêt sur TF-IDF, le vocabulaire est limité à 20 000 colonnes (temps de calcul).
- Les embeddings sont calculés **une seule fois** et sauvegardés (`E_minilm.npy`, `E_roberta.npy`, `E_roberta_sent.npy`), dans l'ordre des lignes de `df`.
- Le jeu de validation n'intervient jamais dans le choix des hyperparamètres : seul le train, découpé en plis, sert à les régler.
- **Évaluation finale** : on retient une configuration par représentation, choisie sur le F1 en validation croisée du train. Chacune est ré-entraînée sur train + validation (27 480 tweets, texte seul), puis prédit `test.csv` (3 534 tweets) **une seule fois**. Aucune configuration n'a été modifiée après avoir vu le test.
 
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
│   └── ML_PROJECT.ipynb   notebook de travail : nettoyage, exploration, expériences de validation, évaluation finale (source des résultats ci-dessous)
├── src/                   version modulaire du même protocole (voir remarque ci-dessous)
│   ├── preprocessing.py   clean_text, split, label_map
│   ├── features.py        TF-IDF, encodage des métadonnées, concaténation
│   ├── models.py          classifieurs et grilles d'hyperparamètres
│   ├── evaluate.py        fonction evaluer() commune
│   ├── embeddings.py      calcul des embeddings (GPU)
│   └── run_experiments.py lance les 6 expériences d'une représentation
├── results/
│   ├── results.csv        les expériences de validation + le plancher
│   ├── results_test.csv   scores finaux sur test.csv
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
 
Ordre d'exécution du notebook : chargement et nettoyage → découpage → exploration → baseline TF-IDF → calcul des embeddings → `lancer("tfidf")`, `lancer("minilm", E_minilm)`, `lancer("roberta", E_roberta)`, `lancer("roberta_latest", E_roberta_sent)` → tableau de comparaison → nettoyage de `test.csv`, embeddings du test, évaluation finale (une seule exécution).
 
**Ne jamais publier de clé d'API.** Le fichier `kaggle.json` ne doit pas figurer dans le dépôt.
 
Remarques sur les embeddings :
 
- `all-MiniLM-L6-v2` s'utilise avec `SentenceTransformer(...).encode(textes)` (384 dimensions).
- `twitter-roberta-base` est un modèle de langue : le vecteur d'un tweet est la **moyenne des vecteurs de ses mots** (padding ignoré, 768 dimensions). Ce modèle attend les mentions sous la forme `@user` et les liens sous la forme `http`.
- Les trois premières représentations n'utilisent aucun modèle affiné sur le sentiment. La quatrième, `cardiffnlp/twitter-roberta-base-sentiment-latest`, est **affinée sur le sentiment** (TweetEval) : elle sert de comparaison de contrôle, pas de modèle « générique ». Il n'a pas été vérifié que les tweets de ce jeu de données n'ont pas servi à son affinage.
- Les embeddings du test sont calculés avec les mêmes modèles (en float16 sur GPU). Pour MiniLM, la similarité cosinus minimale entre les embeddings float32 et float16 vaut 0,9999999 sur 200 tweets : aucun écart entre entraînement et test.
 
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
 
### Quatrième représentation : twitter-roberta-base-sentiment-latest (affiné sur le sentiment)
 
Deuxième exécution du notebook, mêmes découpage et protocole. Les 18 lignes ci-dessus proviennent d'une première exécution : les scores refaits diffèrent de 0,2 point au plus, sauf les forêts (jusqu'à 0,7 point), ce qui donne l'ordre de grandeur de la variabilité d'une exécution à l'autre.
 
| Représentation | Classifieur | Métadonnées | F1 macro | Accuracy | F1 CV ± écart-type | Meilleur paramètre |
|---|---|---|---|---|---|---|
| roberta-sentiment | Régression logistique | non | 0,7663 | 0,7624 | 0,7665 ± 0,0063 | C = 0,1 |
| roberta-sentiment | Régression logistique | oui | 0,7650 | 0,7609 | 0,7654 ± 0,0073 | C = 0,1 |
| roberta-sentiment | SVM | non | 0,7670 | 0,7631 | 0,7697 ± 0,0061 | C = 0,1 |
| roberta-sentiment | SVM | oui | 0,7680 | 0,7640 | 0,7676 ± 0,0067 | C = 0,1 |
| roberta-sentiment | Forêt aléatoire | non | 0,7607 | 0,7566 | 0,7631 ± 0,0068 | profondeur illimitée |
 
### Évaluation finale sur `test.csv` (3 534 tweets, utilisée une seule fois)
 
| Configuration | F1 macro validation | **F1 macro test** | Accuracy test | F1 négatif / neutre / positif (test) |
|---|---|---|---|---|
| TF-IDF + régression logistique (C = 1) | 0,678 | **0,7075** | 0,7057 | 0,676 / 0,689 / 0,757 |
| MiniLM + régression logistique (C = 10) | ≈ 0,688 | **0,7067** | 0,7026 | 0,706 / 0,673 / 0,741 |
| twitter-roberta + SVM (C = 0,1) | 0,7155 | **0,7192** | 0,7156 | 0,719 / 0,687 / 0,752 |
| roberta-sentiment + SVM (C = 0,1) | 0,7670 | **0,7763** | 0,7725 | 0,775 / 0,736 / 0,818 |
 
Bootstrap apparié sur les prédictions du test (2 000 rééchantillonnages, intervalle à 95 %) :
 
| Comparaison | Écart médian de F1 macro | Intervalle à 95 % |
|---|---|---|
| twitter-roberta − TF-IDF | +1,2 point | [−0,3 ; +2,8] |
| MiniLM − TF-IDF | −0,1 point | [−1,7 ; +1,6] |
 
### Conclusions
 
1. **twitter-roberta fait mieux que TF-IDF en validation, mais l'avance n'est pas établie sur le test** : F1 macro 0,7155 (SVM, texte seul) contre 0,6778 pour la meilleure baseline TF-IDF, soit +3,8 points en validation et +2,8 points en validation croisée (environ 4 à 5 écarts-types). Sur `test.csv`, l'avance est de +1,2 point, avec un intervalle à 95 % [−0,3 ; +2,8] : cohérente avec la validation, mais non démontrée sur le test seul.
2. **MiniLM ne se distingue pas de TF-IDF** : +1,0 à +1,2 point en validation, mais seulement +0,2 à +0,3 point en validation croisée pour un écart-type de 0,7 point.
3. **twitter-roberta dépasse MiniLM** d'environ 2,6 points, avec les deux méthodes d'évaluation. Cet écart peut tenir à plusieurs causes qui ne sont pas isolées ici : entraînement sur des tweets, dimension de l'embedding (768 contre 384), taille du modèle, méthode de calcul du vecteur.
4. **Les classifieurs linéaires (régression logistique, SVM) sont équivalents** : l'écart est inférieur à l'écart-type de la validation croisée.
5. **La forêt aléatoire est nettement moins bonne sur les embeddings** (F1 macro 0,61 et 0,63) alors qu'elle égale les modèles linéaires sur TF-IDF : le meilleur classifieur dépend de la représentation.
6. **Les métadonnées n'améliorent aucune expérience.** Pour les 6 modèles linéaires, le score est plus bas avec métadonnées, de 0,2 à 0,9 point en validation croisée comme en validation. Pour la forêt, l'effet est nul. Elles ne sont donc pas utiles pour cette tâche. Avec la quatrième représentation, l'effet est nul (de −0,1 à +0,1 point).
7. **Un modèle affiné sur le sentiment apporte le gain le plus fort** : roberta-sentiment + SVM atteint 0,7670 en validation contre 0,7155 pour twitter-roberta (+5,2 points ; +5,6 en validation croisée), et 0,7763 contre 0,7192 sur le test (+5,7 points). Avec cette représentation, la forêt aléatoire elle-même atteint 0,7607 (contre 0,63 sur les embeddings non affinés) : le choix du classifieur compte peu quand la représentation est déjà adaptée à la tâche. Ce n'est pas une comparaison de représentations génériques : ce modèle a reçu une supervision sur le sentiment. Le bootstrap de cet écart sur le test n'est pas encore calculé.
8. **Sur le test, le classement du haut est conservé**, mais TF-IDF (+3,0 points) et MiniLM (+1,9 point) gagnent plus entre validation et test que les modèles roberta (+0,4 et +0,9 point). Ces écarts dépassent la précision attendue d'environ ±0,8 point par score de test. La cause n'est pas identifiée (25 % de données d'entraînement en plus, échantillon de test). TF-IDF et MiniLM sont indiscernables sur le test.
 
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
 
- Les scores de validation reposent sur un seul découpage de 5 496 tweets : la précision est d'environ ±1 point. Les écarts inférieurs à 1 point ne sont pas interprétables. Le test (3 534 tweets) a une précision d'environ ±0,8 point par score.
- Le meilleur `C` de twitter-roberta et de roberta-sentiment (régression logistique et SVM) est `0,1`, **la valeur la plus petite de la grille** : un `C` encore plus petit pourrait légèrement améliorer ces modèles (grille à étendre, avant tout nouveau test).
- Les hypothèses sur les causes (ambiguïté de la frontière « neutre », rôle du pré-entraînement sur tweets) ne sont pas encore testées : l'analyse qualitative des tweets mal classés reste à faire.
- `class_weight="balanced"` n'est pas testé. Le bootstrap apparié n'est calculé que pour deux comparaisons sur le test (reste : roberta-sentiment contre roberta). La forêt avec métadonnées n'a pas été lancée pour la quatrième représentation.
- L'évaluation finale sur `test.csv` est faite et ne doit plus être refaite avec une configuration modifiée : toute nouvelle décision se prend sur la validation et fait l'objet d'une mention explicite dans le rapport.
 
 
## 8. Calendrier
 
| Période | Objectif | État |
|---|---|---|
| 26 déc. – 2 janv. | Baseline TF-IDF, premiers résultats, lancement des embeddings | **fait** (18 expériences terminées le 26 déc. ; quatrième représentation et évaluation finale sur `test.csv` le 29 déc.) |
| 3 – 5 janv. | Pause (examen du 5 janvier) | |
| 6 – 12 janv. | Analyse d'erreurs, grille de `C` élargie, `class_weight`, bootstrap complémentaire | à faire (bootstrap partiel fait le 29 déc.) |
| 13 – 19 janv. | Figures finales, conclusions | à faire (évaluation finale sur `test.csv` déjà faite) |
| 20 – 24 janv. | Rapport, nettoyage, exécution complète de bout en bout | à faire |
| 25 janv. | Relecture, marge de sécurité | |
| **26 janv.** | **Rendu** | |
 
## 9. Références
 
- Page du cours : <https://ensta-mi201.github.io/>
- Jeu de données : `abhi8923shriv/sentiment-analysis-dataset` (Kaggle)
- Modèles : `sentence-transformers/all-MiniLM-L6-v2` `cardiffnlp/twitter-roberta-base` et `cardiffnlp/twitter-roberta-base-sentiment-latest` (Hugging Face)
- Références bibliographiques (Sentence-BERT, TweetEval) à compléter avec les citations exactes avant le rapport.
 