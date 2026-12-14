# Detection-Cancer-du-sein
# HistoScan : détection du carcinome canalaire infiltrant (IDC) du sein

Application web qui analyse des images histopathologiques (tissu mammaire coloré H&E, vu au microscope) et signale les zones évoquant un **carcinome canalaire infiltrant**. Le modèle est un réseau de neurones convolutif (CNN) entraîné sur des patchs de 50x50 pixels.

> **Avertissement : projet pédagogique.** Cet outil n'est pas un dispositif médical et ne remplace en aucun cas le diagnostic d'un médecin ou d'un anatomopathologiste.

<!-- Ajoute ici une capture d'écran de l'application :
![Aperçu de l'application](docs/apercu.png)
-->

## Fonctionnalités

- Analyse d'un **patch isolé** : verdict « Cancer détecté » ou « Tissu sain » avec le score du modèle.
- Analyse d'**un lot de patchs** : grille de résultats, avec comparaison à la vérité si le nom du fichier se termine par `class0` ou `class1`.
- Analyse d'une **lame entière** : découpage en patchs de 50x50, carte des zones suspectes, verdict global, export du rapport en CSV.
- **Seuil de décision réglable** (0,20 à 0,80) pour arbitrer entre cancers manqués et fausses alertes.
- Rejet automatique des images non colorées (radios, images vides).

## Données

- Dataset : [Breast Histopathology Images](https://www.kaggle.com/datasets/paultimothymooney/breast-histopathology-images) (Kaggle, licence CC0).
- 277 524 patchs de 50x50 pixels, issus de lames de 162 patientes.
- Classe 0 : pas d'IDC (environ 71 %). Classe 1 : IDC (environ 29 %).
- Échantillon utilisé pour l'entraînement : 40 000 patchs tirés au hasard, sans doublons, séparés en 80 % entraînement et 20 % validation (stratifié).

## Méthode

**Prétraitement** : normalisation des pixels entre 0 et 1, suppression des doublons, exclusion des images de taille différente de 50x50.

**Architecture du CNN** :

```
Input (50, 50, 3)
Conv2D(32) + MaxPooling
Conv2D(64) + MaxPooling
Conv2D(64)
Flatten
Dense(64) + Dropout(0,5)
Dense(1, sigmoid)
```

**Entraînement** : optimiseur Adam, perte `binary_crossentropy`, pondération des classes (`class_weight`) pour compenser le déséquilibre, `EarlyStopping`, `ReduceLROnPlateau` et `ModelCheckpoint` sur l'AUC de validation. Entraînement réalisé sur GPU (Google Colab).

## Résultats (ensemble de validation, seuil 0,5)

| Métrique | Modèle de base | Modèle amélioré |
|---|---|---|
| Recall (cancer) | 77 % | **89 %** |
| Précision | 70 % | 63 % |
| Spécificité | 87 % | 80 % |
| Accuracy | 84 % | 82 % |
| AUC | 0,894 | **0,916** |
| Cancers manqués (faux négatifs) | 516 | **245** |

**Choix du seuil.** En contexte médical, rater un cancer est plus grave qu'une fausse alerte. Le seuil par défaut de l'application est donc fixé à **0,40** :

| Seuil | Recall | Précision | Faux négatifs | Faux positifs |
|---|---|---|---|---|
| 0,6 | 84,6 % | 68,5 % | 346 | 872 |
| 0,5 | 89,1 % | 63,3 % | 245 | 1158 |
| **0,4** | **91,4 %** | **58,8 %** | **192** | **1439** |
| 0,3 | 93,7 % | 55,0 % | 142 | 1722 |
| 0,2 | 95,2 % | 50,8 % | 107 | 2067 |

## Installation et lancement

Prérequis : Python 3.10, 3.11 ou 3.12 (TensorFlow ne fonctionne pas avec les versions plus récentes).

```bash
git clone https://github.com/marwa13-ai/Detection-Cancer-du-sein.git
cd Detection-Cancer-du-sein

python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Mac / Linux

pip install -r requirements.txt
streamlit run app.py
```

L'application s'ouvre sur `http://localhost:8501`.

## Structure du projet

```
.
├── app.py                # application Streamlit
├── best_model.keras      # modèle entraîné
├── requirements.txt      # dépendances
├── notebook.ipynb        # entraînement et évaluation (Colab)
└── README.md
```

## Limites

- Le modèle classe des **patchs de 50x50 pixels**, pas des patients. Le verdict « lame » (au moins 5 % de zones suspectes) est une règle heuristique non validée.
- La séparation entraînement / validation est faite **au niveau des images** : des patchs d'une même patiente peuvent se trouver des deux côtés, ce qui rend les performances probablement **optimistes**. Une séparation par patiente serait plus rigoureuse.
- Seuls 14 % du dataset ont été utilisés pour l'entraînement.
- Le modèle est sensible aux différences de coloration et de scanner : il peut mal se comporter sur des images issues d'un autre laboratoire.
- Il détecte uniquement l'IDC, pas les autres types de cancer du sein, ni les lésions bénignes.
- Il ne traite pas les mammographies (images de rayons X), qui nécessitent un autre modèle et un autre jeu de données.

## Perspectives

- Séparation par patiente et validation croisée.
- Entraînement sur l'ensemble du dataset avec augmentation de données.
- Comparaison avec du transfer learning (MobileNetV2, ResNet, EfficientNet).
- Explicabilité avec Grad-CAM.
- Extension aux mammographies (CBIS-DDSM, VinDr-Mammo).

