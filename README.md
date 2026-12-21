# Détection de violence dans des vidéos (RWF-2000)

Classification de clips vidéo en « violence » / « non-violence » avec des **réseaux convolutifs 3D**
qui combinent les images RGB et le **flux optique**, entraînés sur un **petit jeu de données** :
200 vidéos au lieu des 2 000 de RWF-2000.

Projet **individuel** de vision par ordinateur, réalisé pendant mon échange à **Hanyang University**
(Séoul), 2026.

## Ce que j'ai fait

- **Conçu et codé de zéro six architectures** de réseaux convolutifs 3D en PyTorch, sans reprendre
  d'implémentation publique ni de modèle pré-entraîné.
- **Construit toute la chaîne** : prétraitement vidéo avec flux optique, entraînement, sélection des
  modèles, test, puis démo sur une vidéo réelle.
- **Obtenu 0,87 d'AUROC et 80 % de bonnes réponses** avec un modèle de seulement 92 000 paramètres,
  4 fois plus léger que l'approche de référence, sur un jeu de 200 vidéos seulement.
- **Mis en place une évaluation rigoureuse** : sélection sur validation uniquement, moyenne de 3
  checkpoints, test évalué une seule fois.

**Compétences** : Python · PyTorch · CNN 3D · flux optique (Farneback) · OpenCV · scikit-learn ·
évaluation de modèles (AUROC)

![Démo : probabilité de violence au fil d'une vidéo de surveillance (images floutées)](docs/demo_floutee.png)

*Le modèle appliqué à une vidéo inconnue, par fenêtres glissantes de 5 s. Les images sont floutées
volontairement.*

## Résultats

Six architectures entraînées dans les mêmes conditions (30 époques, graine fixe). Pour chacune, les
3 meilleurs checkpoints sont choisis **sur la validation seulement**, puis leurs prédictions sont
moyennées et évaluées une seule fois sur le test.

| Modèle | Paramètres | AUROC test | Exactitude test |
|---|---:|---:|---:|
| **FlowGatedLiteBN** | 92 530 | **0,87** | **80 %** |
| FusionModel | 409 570 | 0,84 | 80 % |
| MyFusionModelV5 | 19 210 | 0,70 | 70 % |
| MyFusionModelV2 | 357 762 | 0,70 | 60 % |
| ThreeBranchModel | 83 106 | 0,68 | 70 % |
| MyFusionModel | 73 835 | 0,57 | 60 % |

Le jeu de test ne compte que **20 vidéos** : 80 % correspond à 16 bonnes réponses, et un écart de
5 points représente une seule vidéo. Ces chiffres donnent un ordre de grandeur, pas un classement fin.

**Ce que j'en retiens**
- Le meilleur modèle est aussi l'un des plus légers : avec 160 vidéos d'entraînement, un réseau
  4 fois plus petit que FusionModel fait au moins aussi bien.
- La sélection sur validation peut tromper : ThreeBranchModel atteignait 0,92 d'AUROC en validation
  (40 vidéos) mais seulement 0,68 en test. D'où le choix de moyenner 3 checkpoints plutôt que de
  garder le seul meilleur.

Détail par checkpoint : [`experiences/resultats_test_top3.csv`](experiences/resultats_test_top3.csv).
Courbes d'entraînement : `experiences/<modèle>/log.txt`.

## Méthode

**Prétraitement** (`01_pretraitement_et_entrainement.ipynb`)
- Chaque vidéo est redimensionnée en 224 × 224.
- Le flux optique dense est calculé par la méthode de **Farneback** entre images consécutives.
- RGB (3 canaux) et flux (2 canaux) sont empilés en un tenseur à 5 canaux, enregistré en `.npy`.
- À l'entraînement : 64 images échantillonnées uniformément, retournement aléatoire.

**Architectures**
- **FusionModel** : ma première architecture, construite à partir du principe décrit dans l'article
  RWF-2000 (sans en reprendre le code). Une branche RGB et une branche flux optique en convolutions
  3D ; la sortie de la branche flux multiplie celle de la branche RGB et sert ainsi de « porte » qui
  laisse passer les zones en mouvement.
- **FlowGatedLiteBN** : version allégée. Les convolutions 3D sont factorisées (spatiale puis
  temporelle, style P3D) et suivies d'une normalisation par lots : 4,4 fois moins de paramètres.
- **ThreeBranchModel** : même principe, avec des branches séparées pour le flux horizontal et le
  flux vertical.
- **MyFusionModel, V2, V5** : autres variantes explorées, plus ou moins profondes (19 210 paramètres pour V5).

**Démo sur une vidéo quelconque** (`03_demo_sur_video.ipynb`) : même prétraitement qu'à
l'entraînement, appliqué par fenêtres glissantes de 5 s. Le notebook produit la courbe de probabilité,
une vidéo annotée et des barres animées.

Le flux optique de Lucas-Kanade codé à la main est dans un autre dépôt :
[computer-vision-playground](https://github.com/sachacogo/computer-vision-playground/blob/main/vision-from-scratch/LucasKanade_FromScratch.py).

## Utilisation

```bash
pip install -r requirements.txt
```

1. Télécharger [RWF-2000](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)
   et placer un sous-ensemble dans `data/RWF-2000/{train,val,test}/{Fight,NonFight}/`.
   Ici : 80 + 80 vidéos d'entraînement, 20 + 20 de validation, 10 + 10 de test.
2. `01_pretraitement_et_entrainement.ipynb` : conversion en `.npy`, puis entraînement.
3. `02_selection_et_test.ipynb` : sélection des checkpoints sur la validation, puis test.
4. `03_demo_sur_video.ipynb` : analyse de n'importe quelle vidéo. Les poids du meilleur modèle sont
   fournis : `experiences/FlowGatedLiteBN/checkpoint_epoch23.pth`.

Le suivi avec Weights & Biases est optionnel.

## Limites

- 200 vidéos au total : les résultats varient sensiblement d'un checkpoint à l'autre.
- RWF-2000 provient de caméras de surveillance ; les performances sur d'autres types de vidéos ne
  sont pas évaluées.
- Un tel système ne doit pas servir à prendre seul une décision concernant une personne.

## Crédits

- Jeu de données : M. Cheng, K. Cai, M. Li, *RWF-2000: An Open Large Scale Video Database for
  Violence Detection*, ICPR 2020. Les vidéos ne sont pas redistribuées ici.
- Démo : vidéo issue d'UCF-Crime (W. Sultani, C. Chen, M. Shah, *Real-world Anomaly Detection in
  Surveillance Videos*, CVPR 2018).
- Modèles, entraînement, sélection et évaluation : travail personnel. Seule la trame de départ des
  notebooks (chargement des données) était fournie par le cours (Heejoon Moon).
