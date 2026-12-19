# Résultats réels de l'IA

## Chiffres
- Données : 15 livres français du domaine public (Projet Gutenberg), 10 094 654 caractères, 104 caractères différents
- Cerveau : mini Transformer, 10,67 millions de paramètres (6 couches, 6 têtes d'attention), contexte de 256 lettres
- Entraînement : 3 500 étapes, 55 min 35 s sur une GTX 1650 (portable), environ 29 millions de lettres lues
- Erreur (perte sur des textes jamais vus) : 4,79 au départ, puis 1,25 à la fin (meilleure : 1,23)
- Fichier de l'IA entraînée : 41 Mo

## L'IA apprend : textes écrits à chaque étape (même graine, sans retouche)
- Étape 0 (0 min) : `xvÈh t)çIwÇtÉ7È)6bKXX9è)qtîLpUüIR7yÉ°6çJxPSmT]A,iowâôÉqaO…`
- Étape 250 (4 min) : `—ous tous nonde les prèsit aptiers. L'etts deu, our enait de pas de partreu…`
- Étape 500 (8 min) : `— Mon! moint apprissyez peuds reu, oui en l'argeaus de partheur ? Vous bien, soust qu'on mois c'est vous?`
- Étape 1000 (16 min) : `— Tos comprenez ce quand il se déserre, c'est que je pouverai sur le coin.`
- Étape 2000 (32 min) : `— Ah! monsieur, monsieur, dit d'Artagnan, résignan, mais d'Artagnan. — Qui reprit la Tréville.`
- Étape 3500 (56 min) : `— Partiendre quelque chose après le cardinal, Athos, et l'arme aura désespéré d'un cheval […] j'admire un homme pour couler dans sa peau, et qui nous la sorte du _Nautilus_ ?`
  (Elle mélange Les Trois Mousquetaires et Vingt mille lieues sous les mers : Athos dans le Nautilus.)

## Tests drôles (graine 3, température 0,8)
- « Le Wi-Fi » → `Le Wi-Fillenormand. Mais la lave où elle a entendu ses premières légères des croyaux oreilles […] --Feu! fit Monsieur Aronnax, reprit le cardinal…`
  (« Wi-Fi » devient Gillenormand, le grand-père des Misérables.)
- « Mon prof de maths » → `Mon prof de mathson, cela me prévend à vos mains, une messe se précipitante, si tu vous avais pris de la peau partie le cardinal comme des enfants…`
- « Il était une fois un gamer » → `Il était une fois un gamercier et qui s'était assis dans une petite fois une tête de moitié qui rougeait le boulevard à l'église…`
- « Le vieillard » → `Le vieillard, et elle marchait de visites et une messe se précipitant à simplement où comprenait un incompatient…`

## Le bouton « folie » (température), même début : « La nuit tombait sur Paris »
- 0,3 (sage) : `…et au milieu de la porte de la plus porte de la conscience de l'autre. Le président de la carte et de la main, et le couvrir de la porte de la porte, le capitaine Nemo…`
  (Trop prudente : elle se répète, « la porte de la porte ».)
- 1,4 (folle) : `--Voyant bien; deia Conspirame, éternel, époques à vieux gueilles. --En effet, monseigneur...--Quelquefois, pens!...`
  (Trop audacieuse : elle invente n'importe quoi.)
