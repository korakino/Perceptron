# Implémentation d'un Perceptron et d'un Réseau de Neurones (MLP) en C (C99)

Ce dépôt regroupe deux étapes successives d'un projet de classification binaire en C :
1. **Partie 1 — Perceptron simple** (branche `perceptron`) : neurone formel unique à activation sigmoïde, entraîné par descente de gradient stochastique (SGD).
2. **Partie 2 — Réseau de neurones multicouche / MLP** (branche `main`) : architecture profonde paramétrable, rétropropagation complète du gradient (*backpropagation*), pré-allocation mémoire des tampons de calcul et optimisation compilateur `-O3`.

---

# Partie 1 : Perceptron monocouche (branche `perceptron`)

Implémentation en C d'un neurone formel à fonction d'activation sigmoïde, entraîné en ligne avec mélange de Fisher-Yates, découpage train/test, normalisation Min-Max et évaluation par matrice de confusion.

## 1.1 Architecture et compilation

### Arborescence
```text
.
├── Makefile
├── README.md
├── Include/
│   ├── dataset.h       # Structures data et norme, chargement CSV, shuffle, split, normalisation
│   └── perceptron.h    # Structures perceptron et matrice, prédiction, entraînement, métriques
├── src/
│   ├── dataset.c       # Gestion mémoire et prétraitement des données
│   ├── perceptron.c    # Modèle monocouche, SGD et calcul des métriques
│   └── main.c          # Point d'entrée CLI et orchestration du pipeline
└── data/
    ├── et.csv
    ├── champignons200.csv
    ├── champignons200hard.csv
    └── champignons20000.csv
```

### Compilation et exécution
Compilation sans warning avec `-Wall -Wextra` :
```bash
make
./output/main <fichier.csv> [epochs] [learning_rate] [ratio] [normalisation]
```
* `fichier.csv` : chemin vers le jeu de données (obligatoire).
* `epochs` : nombre de passages complets sur le jeu d'entraînement (défaut : `100` pour le perceptron, `1000` pour le MLP).
* `learning_rate` : taux d'apprentissage $\eta$ (défaut : `0.1`).
* `ratio` : proportion d'entraînement dans $]0, 1]$ (`1.0` = entraînement sur tout le dataset sans test set ; défaut : `0.8`).
* `normalisation` : `1` pour activer la normalisation Min-Max, `0` sinon (défaut : `1`).

**Validation mémoire (Valgrind) :**
```text
HEAP SUMMARY:
    in use at exit: 0 bytes in 0 blocks
  total heap usage: 94 allocs, 94 frees, 17,040 bytes allocated
All heap blocks were freed -- no leaks are possible
ERROR SUMMARY: 0 errors from 0 contexts
```

## 1.2 Choix d'implémentation et difficultés rencontrées

* **Stockage unifié des lignes (`data`) :** chaque ligne `exemple[i]` alloue `dim` flottants contigus où les `dim - 1` premières colonnes contiennent les caractéristiques $x_1, \dots, x_d$ et la dernière colonne (`dim - 1`) stocke le label (`0` ou `1`).
* **Mélange en place en $\mathcal{O}(1)$ par échange (`melange`) :** l'algorithme de Fisher-Yates échange uniquement les pointeurs de lignes `float *` dans `exemple[]`, sans recopier les flottants à chaque époque.
* **Prévention des fuites d'information (*data leakage*) :** lors d'un découpage train/test (`splitDataset` dans l'ordre du fichier, sans mélange préalable), $\min_j$ et $\max_j$ sont calculés **uniquement** sur `train`, puis appliqués à `train` et `test`.
* **Règle de mise à jour (sigmoïde + entropie croisée binaire) :** la dérivée $\sigma'(z) = \hat{y}(1-\hat{y})$ se simplifie avec le dénominateur de $\frac{\partial \mathcal{L}}{\partial \hat{y}}$, ce qui donne :
  $$w_i \leftarrow w_i + \eta \cdot (y - \hat{y}) \cdot x_i \qquad \text{et} \qquad b \leftarrow b + \eta \cdot (y - \hat{y})$$
* **Corrections effectuées :** correction d'un accès hors limites sur le label (`data.dim` au lieu de `data.dim - 1`) dans la matrice de confusion, sécurisation mémoire lors d'erreurs de lecture CSV (remise à `NULL` systématique), et support de `ratio = 1.0` sans allouer de jeu de test vide.

## 1.3 Résultats expérimentaux

Tests réalisés avec `1000` époques et `lr = 0.1000` :

| Dataset | Taille ($n$) | Split (`ratio`) | Normalisation | Accuracy Train | Accuracy Test | Remarques |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `data/et.csv` | 4 | Non (`1.0`) | Non (`0`) | **100,00 %** | — | Linéairement séparable (`w=[1.78, 1.79], b=-2.94`) |
| `data/ou.csv` | 4 | Non (`1.0`) | Non (`0`) | **100,00 %** | — | Linéairement séparable (`w=[2.52, 2.51], b=-0.59`) |
| `data/champignons.csv` | 40 | Oui (`0.8`) | Oui (`1`) | **100,00 %** | **100,00 %** | Convergence stable (`w=[2.74, 1.85, 1.98, -10.12], b=1.11`) |
| `data/champignons200.csv` | 200 | Oui (`0.8`) | Oui (`1`) | **100,00 %** | **100,00 %** | Convergence symétrique (`w=[17.61, 16.53, 17.02, 17.48], b=-34.78`) |
| `data/champignons200hard.csv` | 200 | Oui (`0.8`) | Oui (`1`) | **99,38 %** | **100,00 %** | Jeu plus bruité (`w=[18.06, 18.61, 19.40, 17.73], b=-36.75`) |
| `data/champignons20000.csv` | 20000 | Oui (`0.8`) | Oui (`1`) | **100,00 %** | **100,00 %** | Passage à l'échelle (`w=[79.76, 79.87, 79.92, 79.87], b=-159.62`) |

### Étude de cas : `data/champignons200.csv`

#### Effet de la normalisation (`1000` époques, `ratio = 0.8`)
| Configuration | `lr` | Normalisation | Accuracy Train | Accuracy Test | F1-score Test | Poids appris / Biais |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Standard (normalisé)** | `0.1` | **Oui (`1`)** | **100,00 %** | **100,00 %** | **100,00 %** | `w=[17.61, 16.53, 17.02, 17.48]` \| `b=-34.78` |
| **Non normalisé (`lr` fort)** | `0.1` | Non (`0`) | 60,62 % | **55,00 %** | **67,86 %** | `w=[4.62, 11.67, -8.31, 23.81]` \| `b=-1958.00` |
| **Non normalisé (`lr` réduit)** | `0.0001` | Non (`0`) | 64,38 % | **60,00 %** | **69,23 %** | `w=[0.0018, 0.0027, -0.0027, 0.0257]` \| `b=-1.97` |

Sans normalisation ($x_i \in [0, 255]$), les mises à jour saturent la sigmoïde (`b = -1958.00`) à `lr = 0.1`, tandis qu'un `lr` réduit (`0.0001`) ralentit trop la convergence. La normalisation Min-Max ramène toutes les entrées dans $[0, 1]$ et assure une convergence stable à `100 %`.

#### Matrice de confusion et choix de la métrique (`champignons200.csv`, test set de 40 exemples)
| | Prédit Positif (`1` : toxique) | Prédit Négatif (`0` : comestible) |
| :--- | :---: | :---: |
| **Réellement Positif (`1` : toxique)** | **TP = 20** | **FN = 0** |
| **Réellement Négatif (`0` : comestible)** | **FP = 0** | **TN = 20** |

* **Accuracy / Précision / Rappel / F1-score :** **100,00 %**
* **Priorité métier :** la classe positive `1` correspond aux champignons toxiques. Un **Faux Négatif (`FN`)** représente un risque vital (intoxication), là où un **Faux Positif (`FP`)** n'entraîne qu'une perte alimentaire. Il faut donc maximiser en priorité le **Rappel** ($\frac{TP}{TP + FN}$) tout en surveillant le **F1-score**.

#### Effet du mélange aléatoire (`shuffle` de Fisher-Yates, `10` époques)
| Configuration | Époques | Accuracy Train | Accuracy Test | TP / FP / FN / TN | Rappel Test | F1-score Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Avec shuffle** | 10 | 98,12 % | 92,50 % | `17 / 0 / 3 / 20` | 85,00 % | 91,89 % |
| **Sans shuffle** | 10 | 99,38 % | 97,50 % | `20 / 1 / 0 / 19` | 100,00 % | 97,56 % |

Sur un faible nombre d'époques, le mélange introduit une variance stochastique due à la non-commutativité de la SGD en ligne. À `1000` époques, les deux convergent à `100,00 %`, mais le *shuffle* reste indispensable pour éviter les biais d'ordre sur des fichiers triés par classe.

### Limite du perceptron simple
Un perceptron monocouche ne peut tracer qu'une **frontière linéaire** (un hyperplan). Dès que les données deviennent non linéairement séparables, il faut passer à un réseau multicouche.

---

# Partie 2 : Réseau de neurones multicouche / MLP (branche `main`)

Extension du projet vers un **Multi-Layer Perceptron (MLP)** générique en C, capable de gérer un nombre arbitraire de couches et de neurones cachés, entraîné par rétropropagation complète du gradient (*backpropagation*).

## 2.1 Architecture et gestion mémoire

Le module `mlp` s'appuie directement sur `perceptron` (chaque neurone d'une couche est un `perceptron *` avec activation sigmoïde) et `dataset`.

* **Initialisation aléatoire des poids :** `init_random()` initialise poids et biais dans $[-0.5, 0.5]$ afin de briser la symétrie entre les neurones d'une même couche (contrairement au perceptron simple initialisé à `0`).
* **Forward pass et rétropropagation (`mlp_maj`) :**
  * Propagation avant couche par couche en stockant les activations dans `fwd->output[i][j]`.
  * Erreur sur la couche de sortie : $\delta_{\text{last}, i} = y - \hat{y}_i$ (cross-entropy + sigmoïde).
  * Rétropropagation dans les couches cachées :
    $$\delta_{i,j} = a_{i,j}(1 - a_{i,j}) \sum_k w^{(i+1)}_{k,j} \cdot \delta_{i+1,k}$$
  * Mise à jour des poids et biais de chaque neurone avec le pas $\eta \cdot \delta_{i,j}$.
* **Architecture modulaire :**
  * `Include/mlp.h` et `src/mlp.c` : création (`create_mlp`), libération (`free_mlp`), prédiction (`mlp_predict`), mise à jour (`mlp_maj`), entraînement (`mlp_entrainement`), évaluation (`mlp_accuracy`, `mlp_remplirMatrice`).
  * `src/main.c` : définition de l'architecture via le tableau `sizes[]`.

## 2.2 Optimisations de performance

Sur un dataset de **20 000 exemples** avec une architecture profonde **`[4 -> 128 -> 64 -> 32 -> 16 -> 8 -> 1]`** (5 couches cachées, 500 époques), deux optimisations majeures ont été mises en place :

1. **Pré-allocation des tampons mémoire (`mlp_entrainement`) :** `fwd.output` et `delta` sont alloués **une seule fois** avant la boucle d'entraînement, réutilisés à chaque exemple dans `mlp_maj`, puis libérés une seule fois à la fin — supprimant des millions d'appels `malloc` / `free`.
2. **Optimisation compilateur (`-O3`) :** ajout de `-O3` dans le `Makefile` pour les unités de calcul (`dataset.o`, `perceptron.o`, `mlp.o`).

**Gain de temps constaté (`500` époques, `lr = 0.005`, `[4 -> 128 -> 64 -> 32 -> 16 -> 8 -> 1]`) :**
* Sans optimisation compilateur : **> 1 heure**
* Avec `-O3` et tampons pré-alloués : **`3m45.989s`** (`sys : 0m0.005s`)

**Validation mémoire (Valgrind) :**
Testé sur `data/new_champignons20000.csv` (10 époques, `[4 -> 4 -> 1]`) :
```text
HEAP SUMMARY:
    in use at exit: 0 bytes in 0 blocks
  total heap usage: 1,088,026 allocs, 1,088,026 frees, 13,535,048 bytes allocated
All heap blocks were freed -- no leaks are possible
ERROR SUMMARY: 0 errors from 0 contexts (suppressed: 0 from 0)
```

## 2.3 Compilation et exécution

```bash
make clean && make
time ./output/main data/new_champignons20000.csv 500 0.005 0.8 1
```

## 2.4 Résultats expérimentaux sur `data/new_champignons20000.csv`

Jeu de données : **20 000 exemples** (16 000 train, 4 000 test), **4 caractéristiques**, normalisation Min-Max activée (`1`).

### Comparaison des architectures
| Architecture | Meilleur `lr` / `epochs` | Accuracy Train | Accuracy Test | F1-score Test |
| :--- | :---: | :---: | :---: | :---: |
| **`[4 -> 4 -> 1]`** | `0.01` / `300` | 95,45 % | 95,17 % | 95,87 % |
| **`[4 -> 8 -> 1]`** | `0.02` / `1000` | 98,14 % | 98,12 % | 98,40 % |
| **`[4 -> 8 -> 4 -> 1]`** | `0.005` / `1000` | 98,43 % | 98,60 % | 98,81 % |
| **`[4 -> 128 -> 64 -> 32 -> 16 -> 8 -> 1]`** | `0.005` / `500` | **99,41 %** | **99,12 %** | **99,26 %** |

### Meilleur résultat obtenu (`[4 -> 128 -> 64 -> 32 -> 16 -> 8 -> 1]`, `500` époques, `lr = 0.005`)
* **Accuracy avant entraînement :** `59,68 %` (train) / `58,95 %` (test)
* **Accuracy après entraînement :** **`99,41 %`** (train) / **`99,12 %`** (test)
* **Matrice de confusion (test set, 4 000 exemples, classe positive = 1) :**

| | Prédit Positif (`1` : toxique) | Prédit Négatif (`0` : comestible) |
| :--- | :---: | :---: |
| **Réellement Positif (`1` : toxique)** | **TP = 2333** | **FN = 25** |
| **Réellement Négatif (`0` : comestible)** | **FP = 10** | **TN = 1632** |

* **Précision :** `99,57 %`
* **Rappel (Recall) :** `98,94 %`
* **F1-score :** `99,26 %`

Sur ce jeu de données plus complexe, le MLP parvient à ne faire que **35 erreurs sur 4 000 exemples de test**, sans surapprentissage notable (écart train/test de seulement `0,29 %`).