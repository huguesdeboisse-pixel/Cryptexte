"""Génère vectors.bin (int8, N x 64) et vocab.txt à partir de fastText cc.fr.300.

Le fichier fastText est trié par fréquence : on lit seulement le début en
streaming, donc pas besoin de télécharger les 1,2 Go complets.
Dépendance : numpy.  Usage : python build_vectors.py
"""
import gzip
import io
import re
import unicodedata
import urllib.request

import numpy as np

URL = "https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.fr.300.vec.gz"
N = 80000      # nombre de mots gardés
DIMS = 64      # dimensions après réduction
# mots simples, avec majuscule initiale autorisée (noms propres)
WORD = re.compile(r"^[A-ZÀÂÄÇÉÈÊËÎÏÔÖÙÛÜŸ]?[a-zàâäçéèêëîïôöùûüÿœæ]{1,}$")


def key(w):
    """Même normalisation que le jeu : minuscules, sans accents."""
    w = w.lower().replace("œ", "oe").replace("æ", "ae")
    return "".join(c for c in unicodedata.normalize("NFD", w) if not unicodedata.combining(c))


words, vecs, seen = [], [], set()
print("Lecture du flux fastText…")
with urllib.request.urlopen(URL) as r, gzip.GzipFile(fileobj=r) as g:
    f = io.TextIOWrapper(g, encoding="utf-8")
    f.readline()  # en-tête "2000000 300"
    for line in f:
        parts = line.rstrip().split(" ")
        w = parts[0]
        if not WORD.match(w) or len(w) < 2 or key(w) in seen:
            continue
        seen.add(key(w))
        words.append(w)
        vecs.append(np.asarray(parts[1:301], dtype=np.float32))
        if len(words) % 5000 == 0:
            print(f"  {len(words)} mots")
        if len(words) >= N:
            break

print("Réduction à", DIMS, "dimensions…")
X = np.stack(vecs)
X /= np.linalg.norm(X, axis=1, keepdims=True)
X -= X.mean(axis=0)
_, _, Vt = np.linalg.svd(X, full_matrices=False)
Y = X @ Vt[:DIMS].T
Y /= np.linalg.norm(Y, axis=1, keepdims=True)

np.round(Y * 127).astype(np.int8).tofile("vectors.bin")
with open("vocab.txt", "w", encoding="utf-8") as out:
    out.write("\n".join(words))
print(f"Terminé : {len(words)} mots, vectors.bin = {len(words) * DIMS / 1e6:.1f} Mo")
