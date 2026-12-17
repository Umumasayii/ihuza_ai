"""Controlled product vocabulary: Kinyarwanda and French words -> English words used in the
tender records, so a request typed in Kinyarwanda or French can match.

Tender texts in Umucyo are mostly English, some French, and very rarely Kinyarwanda. The
model's TF-IDF vocabulary therefore knows "maize", "flour", "beans" but not "ibigori".
This list adds the English equivalents to a free-text request before it is matched (the
original words stay). It covers common goods only; it is NOT a translator, and requests in
other words fall back to whatever the model already knows. Tested in src/tests/test_multilingual.py.
"""
from __future__ import annotations

import re
import unicodedata

# word (lower case, accents removed) -> English words from the tender vocabulary
TERMS: dict[str, str] = {
    # ---- Kinyarwanda: food
    "ifu": "flour", "ibigori": "maize", "ikigori": "maize", "kawunga": "maize flour",
    "ibishyimbo": "beans", "igishyimbo": "beans", "amavuta": "oil", "guteka": "cooking",
    "umuceri": "rice", "isukari": "sugar", "umunyu": "salt", "amata": "milk",
    "inyama": "meat", "amafi": "fish", "amagi": "eggs", "imboga": "vegetables",
    "imbuto": "seeds fruits", "ibirayi": "potatoes", "imyumbati": "cassava",
    "amasaka": "sorghum", "ingano": "wheat", "soya": "soya", "amashaza": "peas",
    "ubunyobwa": "groundnuts", "ibiryo": "food", "amazi": "water", "umugati": "bread",
    "icyayi": "tea", "ikawa": "coffee", "ibitoki": "bananas",
    # ---- Kinyarwanda: agriculture and environment
    "ifumbire": "fertilizer", "ingemwe": "seedlings", "ibiti": "trees", "igiti": "tree",
    "inka": "cows", "ihene": "goats", "inkoko": "chickens", "imiti": "medicines drugs",
    "umuti": "medicine", "ubuhinzi": "agriculture", "ubworozi": "livestock",
    "inyongeramusaruro": "agricultural inputs fertilizer seeds",
    # ---- Kinyarwanda: office, ICT, building, other goods
    "mudasobwa": "computer", "imashini": "machine", "icapiro": "printer",
    "impapuro": "paper", "amakaramu": "pens", "ikaramu": "pen", "telefone": "phone",
    "sima": "cement", "amatafari": "bricks", "amabati": "iron sheets roofing",
    "imisumari": "nails", "irangi": "paint", "intebe": "chairs", "ameza": "tables",
    "ibitanda": "beds", "uburiri": "beds", "imyenda": "clothes uniforms",
    "inkweto": "shoes", "lisansi": "fuel petrol", "esanse": "petrol fuel",
    "mazutu": "diesel fuel", "gaz": "gas", "isabune": "soap", "ibikoresho": "equipment",
    "isuku": "cleaning", "imodoka": "vehicle", "amapine": "tyres tires",
    "matela": "mattresses", "ibitabo": "books",
    # ---- French
    "farine": "flour", "mais": "maize", "haricots": "beans", "haricot": "beans",
    "huile": "oil", "riz": "rice", "sucre": "sugar", "sel": "salt", "lait": "milk",
    "viande": "meat", "poisson": "fish", "oeufs": "eggs", "legumes": "vegetables",
    "pommes": "potatoes", "ble": "wheat", "eau": "water", "pain": "bread",
    "engrais": "fertilizer", "semences": "seeds", "plants": "seedlings",
    "medicaments": "medicines drugs", "medicament": "medicine",
    "ordinateur": "computer", "ordinateurs": "computers", "portable": "laptop",
    "portables": "laptops", "imprimante": "printer", "imprimantes": "printers",
    "papier": "paper", "stylos": "pens", "ciment": "cement", "briques": "bricks",
    "toles": "iron sheets roofing", "peinture": "paint", "chaises": "chairs",
    "tables": "tables", "lits": "beds", "uniformes": "uniforms", "chaussures": "shoes",
    "carburant": "fuel", "essence": "petrol fuel", "gasoil": "diesel fuel",
    "savon": "soap", "pneus": "tyres tires", "vehicule": "vehicle", "matelas": "mattresses",
    "livres": "books", "nettoyage": "cleaning", "reactifs": "reagents",
    "laboratoire": "laboratory",
}

_WORD = re.compile(r"[a-z]+")


def _fold(text: str) -> str:
    t = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in t if not unicodedata.combining(c)).replace("'", " ")


def expand(text: str) -> tuple[str, list[str]]:
    """Return (text + English equivalents, list of words that were translated)."""
    found, extra = [], []
    for w in _WORD.findall(_fold(text)):
        if w in TERMS and w not in found:
            found.append(w)
            extra.append(TERMS[w])
    if not extra:
        return text, []
    return text + " " + " ".join(extra), found
