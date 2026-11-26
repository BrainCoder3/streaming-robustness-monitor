# Repérer qu'un modèle d'IA se dégrade sans connaître les bonnes réponses : comparaison de trois algorithmes de détection en flux

**Doubié Judicael Noé Soulama**, élève ingénieur en 2e année Big Data et IA, ENSA de Tétouan

Note de travail, novembre 2026. Ce n'est pas une publication : c'est l'état de mon travail, que j'aimerais discuter et améliorer.

Code : https://github.com/BrainCoder3/streaming-robustness-monitor (fichiers `src/robustmon/detectors.py` et `src/robustmon/compare.py`)

---

## 1. D'où vient la question

Pendant mes petites expériences sur la robustesse (Whisper face au bruit, un modèle image-texte, un réseau qui reconnaît des actions dans des vidéos), il y avait toujours un détail qui me gênait : c'était moi qui abîmais les données, donc je savais exactement quand le modèle allait souffrir. Dans la vraie vie, personne ne prévient le modèle que le micro est devenu mauvais ou que les photos sont floues. Et souvent, on ne connaît pas non plus la bonne réponse au moment où le modèle répond.

J'ai donc construit un petit système en flux (Apache Kafka, Docker) qui surveille un classifieur d'images et donne l'alerte quand ses entrées se dégradent, **en regardant seulement la confiance du modèle**, jamais les vraies étiquettes. La première version utilisait une seule règle : faire la moyenne de la confiance par blocs de 50 prédictions et donner l'alerte après deux blocs anormaux de suite. Elle fonctionnait (aucune fausse alerte sur 20 essais, détection en 100 événements), mais je ne pouvais pas dire si c'était un bon choix ou simplement le premier qui m'était venu à l'esprit.

D'où la question de ce travail :

> **Pour un même niveau de fausses alertes, quel algorithme remarque la dégradation le plus vite, et à quel coût ?**

C'est une question d'algorithmique (des algorithmes qui lisent un flux une seule fois, avec très peu de mémoire) et de visualisation (il faut pouvoir voir et comparer ce que fait chaque algorithme).

## 2. Les trois algorithmes

Les trois reçoivent exactement la même chose : la confiance de chaque prédiction, une par une. Ils connaissent seulement la moyenne et l'écart type de cette confiance sur des données propres, mesurés une fois au départ.

**a. Fenêtres fixes** (ma règle de départ). On coupe le flux en blocs de 50 événements et on calcule la moyenne de chaque bloc. Un bloc est anormal si sa moyenne passe sous `moyenne − k · écart type / √50`. Je divise par √50 parce que la moyenne de 50 valeurs varie beaucoup moins qu'une valeur seule. Il faut 2 blocs anormaux de suite pour alerter. Je garde seulement une somme et un compteur, donc la mémoire est constante.

**b. EWMA** (moyenne mobile exponentielle). À chaque événement : `z ← λ · confiance + (1 − λ) · z`. Avec λ = 0,1, chaque nouvelle valeur compte pour 10 %, et le passé s'efface petit à petit. On alerte quand `z` descend sous une ligne calculée à partir de l'écart type de `z`. Pour éviter que l'alerte clignote, le retour à la normale se fait sur une deuxième ligne, plus facile à franchir (comme un thermostat).

**c. CUSUM** (somme cumulée, Page, 1954). Chaque événement ajoute sa baisse de confiance, mesurée en écarts types, moins une petite marge `k`. La somme ne descend jamais sous 0 : `S ← max(0, S + baisse − k)`. Sur des données propres, la baisse est en moyenne nulle et S retombe à 0. Si la confiance baisse un peu, mais longtemps, les petits excès s'accumulent et S dépasse un seuil `h`. C'est pour ça que CUSUM est réputé bon pour les petits changements qui durent.

Les trois tournent en temps constant par événement, avec 1 à 3 nombres en mémoire.

## 3. Comment j'ai mesuré

- **Le modèle** : une régression logistique sur les images de chiffres de scikit-learn (8×8 pixels), 97,2 % de bonnes réponses sur des images propres. Je l'ai volontairement gardé simple : ce qui m'intéresse ici, c'est ce qui le surveille.
- **Les fausses alertes** : un long flux de 10 000 images propres. Toute alerte y est une fausse alerte. Je les compte pour 10 000 événements.
- **Le délai de détection** : un flux de 1 600 images en quatre phases (propre, bruit léger σ = 0,3, bruit fort σ = 0,7, de nouveau propre). Je compte le nombre d'événements entre le début du bruit léger et l'alerte. Je fais pareil pour le retour à la normale.
- **20 répétitions** avec des graines aléatoires différentes.
- **Le choix des seuils** : je détaille ce point plus bas, parce que c'est là que j'ai appris le plus.

## 4. Ce que j'ai trouvé

### 4.1 Une erreur de départ instructive : les seuils « de manuel »

J'ai d'abord pris les réglages qu'on trouve dans les cours de cartes de contrôle (EWMA avec L = 3, CUSUM avec h = 8). Résultat :

| Algorithme (seuils de manuel) | Fausses alertes / 10 000 événements | Essais avec au moins une fausse alerte |
|---|---|---|
| Fenêtres fixes (k = 3) | 0 | 0 sur 20 |
| EWMA (λ = 0,1, L = 3) | 26,7 | 20 sur 20 |
| CUSUM (k = 0,5, h = 8) | 8,4 | 20 sur 20 |

Au début, j'ai cru à un bug. En regardant la courbe de confiance (figure 1), j'ai compris : la confiance du modèle n'a pas du tout une forme de cloche. Elle est presque toujours proche de 1, avec de temps en temps des chutes brutales sur des images propres mais difficiles. Les seuils de manuel supposent une loi à peu près normale, donc ils sont trop serrés ici. **La leçon : un seuil doit être calibré sur le vrai comportement du signal, pas recopié.**

### 4.2 Une comparaison équitable : calibrer chaque seuil

Pour comparer honnêtement, j'ai choisi pour chaque algorithme le seuil le plus sensible qui ne donne **aucune fausse alerte sur 20 flux propres de calibration**, puis j'ai mesuré tous les résultats sur **d'autres flux**, avec d'autres graines. Sinon, j'aurais choisi le seuil et mesuré le résultat sur les mêmes données, et le résultat aurait été trop beau.

| Algorithme (seuils calibrés) | Fausses alertes / 10 000 | Délai de détection (médiane) | Délai (min – max) | Retour à la normale (médiane) | Mémoire |
|---|---|---|---|---|---|
| Fenêtres fixes (k = 3) | 0 | 100 | 100 – 100 | 100 | 3 nombres |
| EWMA (λ = 0,1, L = 6,5) | 0 | 90 | 15 – 410 | 8 | 1 nombre |
| **CUSUM (k = 0,5, h = 20)** | **0** | **35** | **16 – 94** | 41 | 1 nombre |

Ce que j'en retiens :

- **À zéro fausse alerte, CUSUM détecte environ 3 fois plus vite que ma règle de départ** (35 événements en médiane contre 100), avec moins de mémoire. C'est cohérent avec sa réputation pour les petits changements qui durent : le bruit léger fait baisser la confiance un peu, mais tout le temps.
- **Les fenêtres fixes sont très régulières** (toujours 100, parce qu'il faut attendre deux blocs entiers), mais elles ne peuvent pas aller plus vite que ça, quel que soit le seuil.
- **L'EWMA calibré m'a déçu** : pour ne jamais donner de fausse alerte, son seuil doit être si large que sa détection devient très variable (de 15 à 410 événements). Sur la figure 1, on voit aussi qu'il hésite pendant le bruit léger : il alerte, revient à la normale, réalerte. En revanche, il revient le plus vite à la normale (8 événements).
- **Le temps de calcul** est de quelques microsecondes par événement pour les trois, avec des variations d'une exécution à l'autre. À cette échelle, il ne départage pas les algorithmes.

### 4.3 Les figures

**Figure 1** (`docs/compare_timeline.png`) : en haut, la confiance de chaque prédiction sur un même flux, avec les phases de bruit en fond. En bas, les périodes où chaque algorithme dit « dégradé ». On voit d'un coup d'œil que CUSUM réagit le premier, que les fenêtres attendent leurs deux blocs et que l'EWMA hésite.

**Figure 2** (`docs/compare_tradeoff.png`) : pour chaque algorithme, chaque point correspond à un seuil différent. En abscisse, les fausses alertes, en échelle logarithmique. En ordonnée, le délai de détection. C'est, à mon avis, la vraie réponse à ma question : on ne peut pas avoir à la fois zéro fausse alerte et une détection instantanée, mais **à nombre de fausses alertes égal, CUSUM est presque toujours plus rapide**, et les fenêtres fixes restent bloquées à 100.

## 5. Ce que ce travail ne montre pas

- Les données sont simples (des chiffres de 8×8 pixels) et le bruit est synthétique. C'est un cadre contrôlé pour étudier les algorithmes, pas une preuve pour de vraies données.
- Un signal de confiance ne voit pas un modèle qui se trompe avec assurance. C'est la limite principale de toute cette approche sans étiquettes.
- J'ai testé un seul réglage de λ pour l'EWMA et un seul `k` pour CUSUM. Un autre choix pourrait changer le classement entre ces deux-là.
- La calibration « zéro fausse alerte sur 20 × 10 000 événements » ne garantit pas zéro fausse alerte pour toujours. Elle dit seulement que les fausses alertes sont rares à cette échelle.
- Le retour à la normale de CUSUM dépend de mon choix de plafonner la somme pendant l'alerte. C'est un choix raisonnable, mais ce n'est pas le seul possible.

## 6. Ce que j'aimerais faire ensuite

- Remplacer les seuils « de manuel » par une calibration plus rigoureuse : estimer le délai moyen entre deux fausses alertes (ce qu'on appelle l'ARL₀ dans la littérature) plutôt que de compter des alertes.
- Tester d'autres valeurs de λ et de `k`, et une version de CUSUM qui s'adapte à la taille du changement.
- Faire la même comparaison sur un signal plus réaliste, par exemple la confiance de Whisper sur de la parole bruitée.
- Construire une visualisation interactive où l'on peut bouger le seuil et voir en direct l'effet sur les alertes.

Je serais très reconnaissant d'avoir votre avis, surtout sur la façon de calibrer les seuils et de présenter les résultats, qui sont les deux points où je me sens le moins sûr de moi.

## Références

1. E. S. Page. *Continuous Inspection Schemes*. Biometrika, 41(1/2), 1954.
2. S. W. Roberts. *Control Chart Tests Based on Geometric Moving Averages*. Technometrics, 1(3), 1959.
3. J. Gama, I. Žliobaitė, A. Bifet, M. Pechenizkiy, A. Bouchachia. *A Survey on Concept Drift Adaptation*. ACM Computing Surveys, 46(4), 2014.
4. D. Hendrycks, K. Gimpel. *A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks*. ICLR, 2017.

## Reproduire

```bash
pip install -r requirements.txt
PYTHONPATH=src python -m robustmon compare     # environ 1 minute, écrit les figures dans docs/
PYTHONPATH=src python -m pytest -q             # 31 tests
```
