"""Étape 1 : récupérer des livres français libres de droits (Projet Gutenberg).

Construit donnees/corpus.txt et donnees/livres.json (la liste des livres, pour la vidéo).
"""
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

DOSSIER = Path(__file__).parent / "donnees"
# Numéros Gutenberg de romans français ; chaque livre est vérifié (langue) avant d'être gardé.
IDS = [17489, 17493, 17494, 17518, 17519, 19657,   # Hugo
       5097, 800, 799, 4791,                       # Verne
       13951, 17989,                               # Dumas
       5711, 14155, 4647, 4646, 11177]             # Zola, Flaubert, Maupassant
UA = {"User-Agent": "mini-ia-educative/1.0"}


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def nettoyer(texte):
    debut = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", texte)
    if debut:
        texte = texte[debut.end():]
    fin = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", texte)
    if fin:
        texte = texte[: fin.start()]
    texte = texte.replace("\r\n", "\n")
    texte = re.sub(r"[ \t]+", " ", texte)
    texte = re.sub(r"\n{3,}", "\n\n", texte)
    # recolle les lignes coupées à 70 caractères à l'intérieur d'un paragraphe
    texte = re.sub(r"(?<!\n)\n(?!\n)", " ", texte)
    return texte.strip()


def entete(brut, champ):
    m = re.search(rf"^{champ}: *(.+)$", brut[:5000], re.M)
    return m.group(1).strip() if m else "?"


def main():
    DOSSIER.mkdir(exist_ok=True)
    livres, textes = [], []
    for num in IDS:
        url = f"https://www.gutenberg.org/cache/epub/{num}/pg{num}.txt"
        try:
            brut = get(url).decode("utf-8", errors="replace")
        except Exception as e:
            print(f"  #{num} échec : {e}")
            continue
        langue, titre, auteur = entete(brut, "Language"), entete(brut, "Title"), entete(brut, "Author")
        if langue.lower() != "french":
            print(f"  #{num} ignoré (langue : {langue}) {titre[:50]}")
            continue
        t = nettoyer(brut)
        if len(t) < 50_000:
            continue
        textes.append(t)
        livres.append({"id": num, "titre": titre, "auteur": auteur, "caracteres": len(t)})
        print(f"  {auteur[:22]:<22} {titre[:55]:<55} {len(t):>9,} car.")
        time.sleep(1)  # politesse envers Gutenberg
    corpus = "\n\n".join(textes)
    # retire les caractères très rares (symboles exotiques, erreurs d'encodage)
    freq = Counter(corpus)
    rares = {c for c, n in freq.items() if n < 50}
    corpus = "".join(c for c in corpus if c not in rares)
    (DOSSIER / "corpus.txt").write_text(corpus, encoding="utf-8")
    (DOSSIER / "livres.json").write_text(json.dumps(livres, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{len(livres)} livres, {len(corpus):,} caractères, {len(set(corpus))} caractères différents")


if __name__ == "__main__":
    main()
