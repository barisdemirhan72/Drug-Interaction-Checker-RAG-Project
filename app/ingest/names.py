"""Drug-name normalization helpers shared by every ingest adapter."""
import re
import unicodedata

# Trailing salt / formulation words that do not change which drug it is.
SALT_WORDS = {
    "hydrochloride", "hcl", "dihydrochloride", "hydrobromide", "sodium", "disodium",
    "potassium", "calcium", "magnesium", "sulfate", "sulphate", "phosphate",
    "acetate", "maleate", "tartrate", "succinate", "mesylate", "besylate",
    "citrate", "bromide", "chloride", "nitrate", "fumarate", "tosylate",
    "dihydrate", "monohydrate", "trihydrate", "anhydrous", "hydrate",
}

# If only one of these remains after stripping, the "salt" word was the drug itself
# (e.g. "potassium chloride" must not collapse into "potassium").
IONS = {"sodium", "potassium", "calcium", "magnesium", "zinc", "iron", "lithium",
        "ammonium", "aluminum", "aluminium"}


def normalize(name: str) -> str:
    """Lowercase, strip accents/punctuation, collapse whitespace."""
    if not name:
        return ""
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    s = re.sub(r"[^a-z0-9\-+ ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# Same substance, different names across sources (US label names vs. DrugBank/DDInter INN names).
# key -> (display name, aliases). Every alias maps to the key, so all adapters agree.
ALIASES: dict[str, tuple[str, tuple[str, ...]]] = {
    "acetylsalicylic acid": ("Aspirin (acetylsalicylic acid)", ("aspirin",)),
    "acetaminophen": ("Acetaminophen (paracetamol)", ("paracetamol",)),
    "albuterol": ("Albuterol (salbutamol)", ("salbutamol",)),
    "epinephrine": ("Epinephrine (adrenaline)", ("adrenaline",)),
    "norepinephrine": ("Norepinephrine (noradrenaline)", ("noradrenaline",)),
    "rifampin": ("Rifampin (rifampicin)", ("rifampicin",)),
    "cyclosporine": ("Cyclosporine (ciclosporin)", ("ciclosporin", "cyclosporin")),
    "glyburide": ("Glyburide (glibenclamide)", ("glibenclamide",)),
    "lidocaine": ("Lidocaine (lignocaine)", ("lignocaine",)),
    "meperidine": ("Meperidine (pethidine)", ("pethidine",)),
    "phenobarbital": ("Phenobarbital (phenobarbitone)", ("phenobarbitone",)),
    "furosemide": ("Furosemide (frusemide)", ("frusemide",)),
    "mesalamine": ("Mesalamine (mesalazine)", ("mesalazine",)),
    "isoproterenol": ("Isoproterenol (isoprenaline)", ("isoprenaline",)),
    "benztropine": ("Benztropine (benzatropine)", ("benzatropine",)),
    "levothyroxine": ("Levothyroxine (thyroxine)", ("thyroxine", "l-thyroxine")),
    "ascorbic acid": ("Ascorbic acid (vitamin C)", ("vitamin c",)),
    "cholecalciferol": ("Cholecalciferol (vitamin D3)", ("vitamin d3",)),
    "ergocalciferol": ("Ergocalciferol (vitamin D2)", ("vitamin d2",)),
    "phytonadione": ("Phytonadione (vitamin K1)",
                     ("vitamin k1", "phylloquinone", "phytomenadione")),
    "acyclovir": ("Acyclovir (aciclovir)", ("aciclovir",)),
    "cephalexin": ("Cephalexin (cefalexin)", ("cefalexin",)),
    "chlorpheniramine": ("Chlorpheniramine (chlorphenamine)", ("chlorphenamine",)),
    "sulfasalazine": ("Sulfasalazine (sulphasalazine)", ("sulphasalazine",)),
    "thiamine": ("Thiamine (vitamin B1)", ("vitamin b1",)),
    "pyridoxine": ("Pyridoxine (vitamin B6)", ("vitamin b6",)),
}
ALIAS_TO_KEY: dict[str, str] = {
    normalize(a): key for key, (_, aliases) in ALIASES.items() for a in (key, *aliases)
}


def display_for(key: str, fallback: str) -> str:
    return ALIASES[key][0] if key in ALIASES else fallback


def canonical(name: str) -> str:
    """Canonical key for a drug: normalized, parentheticals removed, salts stripped,
    and known alternative names mapped to one key (e.g. aspirin -> acetylsalicylic acid)."""
    if not name:
        return ""
    s = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", str(name))
    tokens = normalize(s).split()
    if not tokens:
        return ""
    while len(tokens) > 1 and tokens[-1] in SALT_WORDS:
        remainder = tokens[:-1]
        if len(remainder) == 1 and remainder[0] in IONS:
            break
        tokens = remainder
    key = " ".join(tokens)
    return ALIAS_TO_KEY.get(key, key)
