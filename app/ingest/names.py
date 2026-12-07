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


def canonical(name: str) -> str:
    """Canonical key for a drug: normalized, parentheticals removed, salts stripped."""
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
    return " ".join(tokens)
