"""Étape 2 : entraîner l'IA sur le corpus, en gardant une trace de chaque étape pour la vidéo.

python entrainer.py            -> entraînement complet
python entrainer.py --essai    -> 60 itérations pour mesurer la vitesse

Le journal (journal/journal.json) contient, à chaque étape, la perte et un texte écrit par l'IA.
"""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from cerveau import Config, MiniGPT

ICI = Path(__file__).parent
DEBUT_TEXTE = "\n\n"  # on laisse l'IA commencer un nouveau paragraphe librement


def charger_donnees():
    texte = (ICI / "donnees" / "corpus.txt").read_text(encoding="utf-8")
    lettres = sorted(set(texte))
    stoi = {c: i for i, c in enumerate(lettres)}
    data = np.array([stoi[c] for c in texte], dtype=np.uint8)
    n = int(0.9 * len(data))
    return lettres, stoi, torch.from_numpy(data[:n].astype(np.int64)), torch.from_numpy(data[n:].astype(np.int64))


def lot(data, taille, contexte, device):
    ix = torch.randint(len(data) - contexte - 1, (taille,))
    x = torch.stack([data[i:i + contexte] for i in ix])
    y = torch.stack([data[i + 1:i + contexte + 1] for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--iterations", type=int, default=3500)
    p.add_argument("--lot", type=int, default=32)
    p.add_argument("--eval-tous", type=int, default=250)
    p.add_argument("--essai", action="store_true")
    p.add_argument("--fp16", action="store_true", help="demi-précision (plus lent sur GTX 1650)")
    a = p.parse_args()
    if a.essai:
        a.iterations, a.eval_tous = 60, 1000

    torch.manual_seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Appareil : {device} {torch.cuda.get_device_name(0) if device == 'cuda' else ''}", flush=True)

    lettres, stoi, train, val = charger_donnees()
    c = Config(vocab=len(lettres))
    modele = MiniGPT(c).to(device)
    print(f"Paramètres : {modele.parametres() / 1e6:.2f} millions | corpus : {len(train) + len(val):,} caractères", flush=True)

    opt = torch.optim.AdamW(modele.parameters(), lr=1e-3, betas=(0.9, 0.99), weight_decay=0.1)
    demi = a.fp16 and device == "cuda"  # la GTX 1650 est plus rapide en fp32
    scaler = torch.amp.GradScaler(enabled=demi)
    amp = torch.autocast(device_type=device, dtype=torch.float16, enabled=demi)

    def lr(it):
        if it < 100:
            return 1e-3 * (it + 1) / 100
        r = (it - 100) / max(1, a.iterations - 100)
        return 1e-4 + 0.5 * (1e-3 - 1e-4) * (1 + math.cos(math.pi * r))

    def decoder(t):
        return "".join(lettres[i] for i in t)

    @torch.no_grad()
    def evaluer():
        # sauvegarde l'aléatoire de l'entraînement, pour que l'évaluation ne le perturbe pas
        etat_cpu = torch.get_rng_state()
        etat_gpu = torch.cuda.get_rng_state() if device == "cuda" else None
        modele.eval()
        res = {}
        for nom, d in (("train", train), ("val", val)):
            pertes = []
            for _ in range(20):
                x, y = lot(d, a.lot, c.contexte, device)
                with amp:
                    _, perte = modele(x, y)
                pertes.append(perte.item())
            res[nom] = round(sum(pertes) / len(pertes), 4)
        torch.manual_seed(42)  # même graine à chaque étape : on compare les progrès à armes égales
        idx = torch.tensor([[stoi[ch] for ch in DEBUT_TEXTE]], device=device)
        with amp:
            texte = decoder(modele.ecrire(idx, 400, temperature=0.8)[0].tolist())[len(DEBUT_TEXTE):]
        modele.train()
        torch.set_rng_state(etat_cpu)
        if etat_gpu is not None:
            torch.cuda.set_rng_state(etat_gpu)
        return res, texte

    dossier = ICI / ("journal_essai" if a.essai else "journal")
    dossier.mkdir(exist_ok=True)
    journal, t0 = [], time.time()
    f_pertes = open(dossier / "pertes.csv", "w", newline="", encoding="utf-8")
    w = csv.writer(f_pertes)
    w.writerow(["iteration", "minutes", "perte"])

    def noter(it):
        res, texte = evaluer()
        minutes = round((time.time() - t0) / 60, 2)
        journal.append({"iteration": it, "minutes": minutes, "perte_train": res["train"],
                        "perte_val": res["val"], "texte": texte})
        (dossier / "journal.json").write_text(json.dumps(journal, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n=== itération {it} | {minutes} min | perte train {res['train']} | val {res['val']}\n{texte[:200]}\n",
              flush=True)

    noter(0)
    modele.train()
    t_essai = time.time()
    for it in range(1, a.iterations + 1):
        for g in opt.param_groups:
            g["lr"] = lr(it)
        x, y = lot(train, a.lot, c.contexte, device)
        with amp:
            _, perte = modele(x, y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(perte).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if it % 10 == 0:
            w.writerow([it, round((time.time() - t0) / 60, 3), round(perte.item(), 4)])
            f_pertes.flush()
        if it % 100 == 0:
            print(f"it {it} perte {perte.item():.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if it % a.eval_tous == 0 or it == a.iterations:
            noter(it)
            torch.save({"modele": modele.state_dict(), "config": c.__dict__, "lettres": lettres},
                       dossier / "modele.pt")
    f_pertes.close()

    if a.essai:
        it_s = a.iterations / (time.time() - t_essai)
        print(f"Vitesse : {it_s:.2f} itérations/s -> 3500 itérations ≈ {3500 / it_s / 60:.0f} min "
              f"| mémoire GPU max {torch.cuda.max_memory_allocated() / 1e9:.2f} Go" if device == "cuda" else "")


if __name__ == "__main__":
    main()
