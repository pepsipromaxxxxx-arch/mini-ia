"""Étape 3 : faire écrire l'IA entraînée.

python ecrire.py "Le vieillard" --longueur 500 --temperature 0.8 --graine 1
"""
import argparse
from pathlib import Path

import torch

from cerveau import Config, MiniGPT

ICI = Path(__file__).parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("debut", nargs="?", default="\n\n", help="début du texte")
    p.add_argument("--longueur", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8, help="plus bas = plus sage, plus haut = plus fou")
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--modele", default=str(ICI / "journal" / "modele.pt"))
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.modele, map_location=device)
    lettres = ck["lettres"]
    stoi = {c: i for i, c in enumerate(lettres)}
    modele = MiniGPT(Config(**ck["config"])).to(device)
    modele.load_state_dict(ck["modele"])
    modele.eval()

    inconnues = [c for c in a.debut if c not in stoi]
    if inconnues:
        raise SystemExit(f"Caractères inconnus de l'IA : {inconnues}")
    torch.manual_seed(a.graine)
    idx = torch.tensor([[stoi[c] for c in a.debut]], device=device)
    sortie = modele.ecrire(idx, a.longueur, temperature=a.temperature)[0].tolist()
    print("".join(lettres[i] for i in sortie).strip())


if __name__ == "__main__":
    main()
