# Implémentation d'un Perceptron en C (C99)

Implémentation complète en C d'un neurone formel (perceptron) à fonction d'activation sigmoïde, entraîné par descente de gradient stochastique (en ligne) avec mélange de Fisher-Yates, découpage train/test, normalisation Min-Max et évaluation par matrice de confusion.

---

## 1. Architecture et compilation

### Arborescence du projet
```text
.
├── Makefile
├── README.md
├── Include/
│   ├── dataset.h       # Structures data et norme, chargement CSV, shuffle, split, normalisation
│   └── perceptron.h    # Structures perceptron et matrice, prédiction, entraînement, métriques
├── src/
│   ├── dataset.c       # Implémentation de la gestion mémoire et du prétraitement des données
│   ├── perceptron.c    # Implémentation du modèle, de la SGD et du calcul des métriques
│   └── main.c          # Point d'entrée CLI, orchestration du pipeline et libération mémoire
└── data/
    ├── et.csv
    ├── champignons200.csv
    ├── champignons200hard.csv
    └── champignons20000.csv
```

### Compilation et exécution
Le projet compile sans aucun avertissement avec les drapeaux `-Wall -Wextra` :
```bash
make
```

**Syntaxe d'exécution :**
```bash
./output/main <fichier.csv> [epochs] [learning_rate] [ratio] [normalisation]
```
* `fichier.csv` : chemin vers le jeu de données (obligatoire).
* `epochs` : nombre de passages complets sur le jeu d'entraînement (défaut : `100`).
* `learning_rate` : taux d'apprentissage $\eta$ (défaut : `0.1`).
* `ratio` : proportion d'entraînement dans $]0, 1]$ (`1.0` = entraînement sur tout le dataset sans test set ; défaut : `0.8`).
* `normalisation` : `1` pour activer la normalisation Min-Max, `0` sinon (défaut : `1`).

**Validation mémoire (Valgrind) :**
Testé avec `valgrind` (aucune fuite mémoire détectée) :
```text
HEAP SUMMARY:
    in use at exit: 0 bytes in 0 blocks
  total heap usage: 94 allocs, 94 frees, 17,040 bytes allocated
All heap blocks were freed -- no leaks are possible
ERROR SUMMARY: 0 errors from 0 contexts
```

---

## 2. Choix d'implémentation et difficultés rencontrées

### Choix d'architecture et structures de données
* **Stockage unifié des lignes (`data`) :** chaque ligne `exemple[i]` alloue `dim` flottants contigus où les `dim - 1` premières colonnes contiennent les caractéristiques $x_1, \dots, x_{d}$ et la dernière colonne (`dim - 1`) stocke le label (`0` ou `1`). Le perceptron est initialisé avec `perc->dim = dataset.dim - 1` et lit naturellement les `perc->dim` premières cases sans recopie de tableau.
* **Mélange en place en $\mathcal{O}(1)$ par échange (`melange`) :** l'algorithme de Fisher-Yates échange uniquement les pointeurs de lignes `float *` dans `exemple[]`, évitant toute copie de flottants à chaque époque.
* **Prévention des fuites d'information (*data leakage*) :** lors d'un découpage train/test (`splitDataset` dans l'ordre du fichier, sans mélange préalable), les paramètres $\min_j$ et $\max_j$ sont calculés **uniquement** sur `train`, puis appliqués à `train` et `test`.
* **Règle de mise à jour (descente de gradient) :** en combinant la fonction sigmoïde $\sigma(z) = \frac{1}{1 + e^{-z}}$ et la perte d'entropie croisée binaire $\mathcal{L} = -\left[y\ln(\hat{y}) + (1-y)\ln(1-\hat{y})\right]$, le facteur $\sigma'(z) = \hat{y}(1-\hat{y})$ se simplifie avec le dénominateur de $\frac{\partial \mathcal{L}}{\partial \hat{y}} = \frac{\hat{y}-y}{\hat{y}(1-\hat{y})}$, aboutissant à :
  $$w_i \leftarrow w_i + \eta \cdot (y - \hat{y}) \cdot x_i \qquad \text{et} \qquad b \leftarrow b + \eta \cdot (y - \hat{y})$$

### Difficultés rencontrées et solutions apportées
1. **Gestion des indices et double pointeur :** correction d'un accès hors limites sur le label (`data.dim` au lieu de `data.dim - 1`) lors du remplissage de la matrice de confusion, ainsi que du passage de pointeur (`perc` au lieu de `&perc`), détectés grâce à `-Wall -Wextra` et Valgrind.
2. **Sécurisation mémoire CSV & mode sans split :** remise à `NULL` systématique des pointeurs après libération partielle en cas d'erreur de lecture CSV afin d'écarter tout risque de *double free*, et adaptation de `splitDataset` pour accepter `ratio = 1.0` (`test.n = 0`) sans allouer de jeu de test vide.

---

## 3. Résultats expérimentaux sur les jeux de données

Tests réalisés avec `1000` époques et `lr = 0.1000` :

| Dataset | Taille ($n$) | Split (`ratio`) | Normalisation | Accuracy Train | Accuracy Test | Remarques |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `data/et.csv` | 4 | Oui (`0.8`) | Non (`0`) | **100,00 %** | **0,00 %*** | *3 train (classe 0) / 1 test (classe 1)* (`w=[-1.29, -1.29], b=-5.11`) |
| `data/champignons200.csv` | 200 | Oui (`0.8`) | Oui (`1`) | **100,00 %** | **100,00 %** | Convergence symétrique (`w=[17.61, 16.53, 17.02, 17.48], b=-34.78`) |
| `data/champignons200hard.csv` | 200 | Oui (`0.8`) | Oui (`1`) | **99,38 %** | **100,00 %** | Jeu plus bruité (`w=[18.06, 18.61, 19.40, 17.73], b=-36.75`) |
| `data/champignons20000.csv` | 20000 | Oui (`0.8`) | Oui (`1`) | **100,00 %** | **100,00 %** | Passage à l'échelle (`w=[79.76, 79.87, 79.92, 79.87], b=-159.62`) |

*\*Note sur `et.csv` : avec un split par défaut de `0.8`, les 3 exemples de classe `0` sont placés en entraînement et l'unique exemple de classe `1` en test. Le modèle n'ayant jamais vu la classe `1` à l'entraînement, il prédit `0`. Sans split (`ratio = 1.0`), il converge vers `100 %`.*
| `data/et.csv` | Non (`1.0`) | Non (`0`) | 100 | **100,00 %** | — | Linéairement séparable (`w=[1.78, 1.79], b=-2.94`) |
| `data/ou.csv` | Non (`1.0`) | Non (`0`) | 100 | **100,00 %** | — | Linéairement séparable (`w=[2.52, 2.51], b=-0.59`) |
| `data/champignons.csv` | Oui (`0.8`) | Oui (`1`) | 100 | **100,00 %** | **100,00 %** | Convergence stable (`w=[2.74, 1.85, 1.98, -10.12], b=1.11`) |

---

## 4. Étude de cas : `data/champignons200.csv`

### 4.1 Comparaison de convergence avec et sans normalisation (`1000` époques, `ratio = 0.8`)

Les quatre critères morphologiques des champignons (diamètre du chapeau, hauteur du pied, intensité de couleur, diamètre du pied) s'étendent de `0` à `255`.

| Configuration | `lr` | Normalisation | Accuracy Train | Accuracy Test | F1-score Test | Poids appris / Biais |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Standard (normalisé)** | `0.1` | **Oui (`1`)** | **100,00 %** | **100,00 %** | **100,00 %** | `w=[17.61, 16.53, 17.02, 17.48]` \| `b=-34.78` |
| **Non normalisé (`lr` fort)** | `0.1` | Non (`0`) | 60,62 % | **55,00 %** | **67,86 %** | `w=[4.62, 11.67, -8.31, 23.81]` \| `b=-1958.00` |
| **Non normalisé (`lr` réduit)** | `0.0001` | Non (`0`) | 64,38 % | **60,00 %** | **69,23 %** | `w=[0.0018, 0.0027, -0.0027, 0.0257]` \| `b=-1.97` |

**Analyse :**
* **Divergence sans normalisation (`lr = 0.1`) :** la mise à jour $\Delta w_i = \eta (y - \hat{y}) x_i$ est proportionnelle à $x_i \in [0, 255]$. À `lr = 0.1`, les sauts de poids deviennent disproportionnés et le biais explose (`b = -1957.9983`), saturant la sigmoïde et bloquant l'apprentissage (`55,00 %` d'accuracy en test, `17` faux positifs).
* **Convergence trop lente avec `lr` réduit (`0.0001`) :** réduire le taux d'apprentissage empêche l'explosion numérique des poids mais ralentit fortement la descente de gradient. Après `1000` époques, le modèle plafonne à `60,00 %` en test (`14` faux positifs, `2` faux négatifs).
* **Stabilité avec la normalisation Min-Max (`lr = 0.1`) :** ramener toutes les caractéristiques dans $[0, 1]$ stabilise les pas de mise à jour et permet d'atteindre `100,00 %` d'accuracy et de F1-score sur le jeu de test.

### 4.2 Matrice de confusion et métriques sur le jeu de test

À convergence (`1000` époques, `lr = 0.1`, `ratio = 0.8`, `normalisation = 1`, `classe_positive = 1`) sur les `40` exemples de test de `champignons200.csv` :

| | Prédit Positif (`1` : toxique) | Prédit Négatif (`0` : comestible) |
| :--- | :---: | :---: |
| **Réellement Positif (`1` : toxique)** | **TP = 20** | **FN = 0** |
| **Réellement Négatif (`0` : comestible)** | **FP = 0** | **TN = 20** |

* **Accuracy :** $\frac{TP + TN}{TP + FP + TN + FN} = \frac{20 + 20}{40} = \mathbf{100,00\ \%}$
* **Précision :** $\frac{TP}{TP + FP} = \frac{20}{20 + 0} = \mathbf{100,00\ \%}$
* **Rappel (Recall) :** $\frac{TP}{TP + FN} = \frac{20}{20 + 0} = \mathbf{100,00\ \%}$
* **F1-score :** $2 \times \frac{1.0 \times 1.0}{1.0 + 1.0} = \mathbf{100,00\ \%}$

### 4.3 Choix de la classe positive et métrique prioritaire
* **Classe positive (`1 = non comestible`) :** `label = 1` correspond aux champignons toxiques et `label = 0` aux champignons comestibles. Définir la classe `1` comme classe positive place l'événement critique (le danger) au cœur des métriques de détection.
* **Métrique à privilégier (Rappel / Recall) :** l'asymétrie du coût des erreurs est vitale :
  * un **Faux Négatif (`FN`)** classe un champignon toxique (`1`) comme comestible (`0`), exposant les habitants à une intoxication mortelle ;
  * un **Faux Positif (`FP`)** rejette un champignon comestible (`0`), entraînant uniquement un gaspillage alimentaire sans danger.
  Il faut donc maximiser en priorité le **Rappel** ($\frac{TP}{TP + FN}$) pour garantir `FN = 0` (aucun champignon toxique ne doit passer), tout en surveillant le **F1-score** pour éviter un classifieur trivial qui rejetterait 100 % de la récolte.

### 4.4 Conclusion : peut-on faire confiance au perceptron pour remplacer le vieux sage ?
**Non, pas en autonomie complète.** Bien que le modèle atteigne `100,00 %` sur `champignons200.csv`, `champignons200hard.csv` (test) et `champignons20000.csv` (4 000 exemples de test), il ne doit rester qu'un outil d'aide à la décision :
1. **Frontière purement linéaire :** un perceptron monocouche ne sépare l'espace que par un hyperplan ; il échouerait face à des critères de toxicité non linéairement séparables dans la nature.
2. **Dépendance critique à la normalisation :** comme le montre le test à `55,00 %` sans normalisation, le modèle est très sensible au prétraitement des entrées.
3. **Risque vital :** dans un problème où une seule erreur (`FN`) peut être mortelle, la validation sur des données synthétiques ne remplace pas une expertise humaine.

---

## 5. Effet du mélange aléatoire (`shuffle` de Fisher-Yates)

Test réalisé sur `data/champignons200.csv` (`lr = 0.1`, `ratio = 0.8`, `normalisation = 1`) sur `10` époques en désactivant temporairement `melange()` en début d'époque :

| Configuration | Époques | Accuracy Train | Accuracy Test | TP / FP / FN / TN | Rappel Test | F1-score Test |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Avec shuffle** | 10 | 98,12 % | 92,50 % | `17 / 0 / 3 / 20` | 85,00 % | 91,89 % |
| **Sans shuffle** | 10 | 99,38 % | 97,50 % | `20 / 1 / 0 / 19` | 100,00 % | 97,56 % |

**Explication :**
* Sur un faible nombre d'époques (`10`), le mélange introduit une **variance stochastique** liée au caractère non commutatif des mises à jour en ligne (SGD) : selon l'ordre des derniers exemples vus en fin d'époque, la frontière oscille légèrement (`3` FN avec shuffle contre `1` FP sans shuffle).
* Dès `1000` époques, les deux configurations convergent totalement vers `100,00 %`. Le *shuffle* demeure toutefois indispensable en pratique pour prévenir le biais de récence sur des fichiers triés par étiquette.
* Sur `champignons.csv`, l'effet du *shuffle* reste **modéré** car les lignes du fichier CSV ne sont pas regroupées par classe : les exemples `0` et `1` y sont déjà entrelacés, ce qui évite que les poids ne soient poussés dans une seule direction pendant toute une demi-époque.
* Sur un faible nombre d'époques et un petit jeu d'entraînement (`32` exemples), le mélange introduit une **variance stochastique** liée au caractère non commutatif des mises à jour en ligne (SGD) : selon l'ordre des derniers exemples vus en fin d'époque, la frontière converge légèrement plus vite ou plus lentement. Dès `20` époques, les deux approches rejoignent `100,00 %`, mais le *shuffle* demeure indispensable pour prévenir le biais de récence sur des fichiers triés par étiquette.
