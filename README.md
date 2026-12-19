# Mini IA : une IA qui apprend à écrire en français, de A à Z

Une vraie petite intelligence artificielle, créée à partir de zéro et entraînée en **55 minutes sur un PC portable** (GTX 1650).
Elle a lu 15 romans français du domaine public, et elle a appris toute seule à écrire… à la manière de Victor Hugo et d'Alexandre Dumas.

> — Partiendre quelque chose après le cardinal, Athos, et l'arme aura désespéré d'un cheval […] j'admire un homme pour couler dans sa peau, et qui nous la sorte du Nautilus ?
>
> *— écrit par l'IA après 3 500 étapes d'entraînement*

## Ce qu'elle fait

Elle lit du texte **lettre par lettre** et apprend à **deviner la lettre suivante**. C'est le même principe que ChatGPT, en miniature.
Une fois entraînée, elle invente du texte : on lui donne un début, elle écrit la suite.

| | |
|---|---|
| Architecture | Mini Transformer (comme GPT) : 6 couches, 6 têtes d'attention |
| Taille | 10,67 millions de paramètres |
| Données | 15 romans français (Hugo, Verne, Dumas, Zola, Flaubert, Voltaire), 10 094 654 caractères |
| Entraînement | 3 500 étapes, 55 min sur une GTX 1650 de PC portable |
| Erreur (perte) | 4,79 au départ, 1,25 à la fin |

Ce n'est **pas** un chatbot : elle ne répond pas aux questions et ne comprend pas ce qu'elle écrit. Elle imite le style des livres qu'elle a lus.

## Essayer l'IA déjà entraînée (5 minutes)

Il faut [Python 3.10 ou plus](https://www.python.org/downloads/).

```bash
pip install torch numpy
python ecrire.py "Le Wi-Fi"
```

Exemples réels :

| Début donné | Ce qu'elle écrit |
|---|---|
| `Le Wi-Fi` | Le Wi-Fillenormand. Mais la lave où elle a entendu ses premières légères des croyaux oreilles… |
| `Mon prof de maths` | Mon prof de mathson, cela me prévend à vos mains, une messe se précipitante… |
| `Il était une fois un gamer` | Il était une fois un gamercier et qui s'était assis dans une petite fois… |

Options utiles :

```bash
python ecrire.py "La nuit tombait sur Paris" --temperature 0.3   # sage (elle se répète)
python ecrire.py "La nuit tombait sur Paris" --temperature 1.4   # folle (n'importe quoi)
python ecrire.py "Le vieillard" --longueur 1000 --graine 7       # plus long, autre tirage
```

## L'entraîner soi-même

```bash
python donnees.py      # télécharge les 15 livres depuis le Projet Gutenberg (environ 10 Mo de texte)
python entrainer.py    # entraîne l'IA (environ 1 h sur une GTX 1650, beaucoup plus long sans carte graphique)
python ecrire.py "Le vieillard"
```

Pendant l'entraînement, `journal/journal.json` garde à chaque étape l'erreur et un texte écrit par l'IA, pour voir ses progrès : du charabia complet, puis les espaces, les dialogues, les vrais mots… et d'Artagnan.

Pour une carte graphique NVIDIA, installe la version de PyTorch qui l'utilise (voir [pytorch.org](https://pytorch.org/get-started/locally/)), par exemple :

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu130
```

### L'entraîner sur autre chose

Remplace `donnees/corpus.txt` par n'importe quel texte (paroles de rap, recettes, noms de Pokémon…) puis relance `python entrainer.py`. Ce qu'elle lit décide de ce qu'elle écrit. Il faut au moins quelques centaines de milliers de caractères.

## Les fichiers

| Fichier | Rôle |
|---|---|
| `cerveau.py` | Le cerveau de l'IA : le mini Transformer (moins de 100 lignes) |
| `donnees.py` | Télécharge et nettoie les livres |
| `entrainer.py` | L'entraînement, avec le journal des progrès |
| `ecrire.py` | Fait écrire l'IA entraînée |
| `journal/modele.pt` | L'IA déjà entraînée (41 Mo) |
| `journal/journal.json` | Ce qu'elle écrivait toutes les 250 étapes |
| `journal/pertes.csv` | La courbe d'erreur pendant l'entraînement |
| `resultats.md` | Les chiffres et les textes réels |

## Pièges rencontrés (et solutions)

- **Windows refuse de charger la carte graphique** (`WinError 206 : nom de fichier trop long`) : le dossier de l'environnement Python a un chemin trop long. Crée-le dans un dossier court, par exemple `C:\Users\toi\.venvs\mini-ia`.
- **Le mode « demi-précision » (fp16) est plus lent sur les GTX 16xx** : sur une GTX 1650, une étape prend 3,76 s en fp16 contre 0,88 s en précision normale. `entrainer.py` utilise donc la précision normale par défaut (option `--fp16` pour essayer l'autre).
- **`pip` échoue avec `CERTIFICATE_VERIFY_FAILED`** : un antivirus qui inspecte les connexions HTTPS peut provoquer ça. Ajoute `--use-feature=truststore` à `pip install` pour utiliser les certificats de Windows, sans désactiver la vérification.

## Crédits et licence

- Les livres viennent du [Projet Gutenberg](https://www.gutenberg.org/) et sont dans le domaine public. Ils ne sont pas inclus dans ce dépôt : `donnees.py` les télécharge.
- Code sous licence MIT (voir `LICENSE`) : tu peux l'utiliser, le modifier et le partager librement.
