"""Map pharmacologic classes (openFDA EPC strings) to words labels use for the whole class.

e.g. the warfarin label says "NSAIDs", never "ibuprofen"; matching class terms lets us
find that passage. Curated and deliberately small: extend it as you meet gaps.
"""
CLASS_TERMS: dict[str, tuple[str, ...]] = {
    "nonsteroidal anti-inflammatory drug": ("nsaid", "nonsteroidal anti-inflammatory"),
    "angiotensin converting enzyme inhibitor": ("ace inhibitor", "angiotensin converting enzyme",
                                                "angiotensin-converting enzyme"),
    "hmg-coa reductase inhibitor": ("statin", "hmg-coa reductase inhibitor"),
    "proton pump inhibitor": ("proton pump inhibitor", "proton-pump inhibitor"),
    "serotonin reuptake inhibitor": ("ssri", "serotonin reuptake inhibitor"),
    "monoamine oxidase inhibitor": ("maoi", "monoamine oxidase inhibitor"),
    "beta-adrenergic blocker": ("beta-blocker", "beta blocker", "beta-adrenergic blocking"),
    "benzodiazepine": ("benzodiazepine",),
    "opioid agonist": ("opioid",),
    "vitamin k antagonist": ("anticoagul", "coumarin", "blood thinner", "blood thinning"),
    "anticoagulant": ("anticoagul", "blood thinner", "blood thinning"),
    "platelet aggregation inhibitor": ("antiplatelet", "platelet aggregation inhibitor",
                                       "platelet inhibitor"),
    "thiazide diuretic": ("thiazide",),
    "loop diuretic": ("loop diuretic",),
    "azole antifungal": ("azole antifungal",),
    "macrolide antimicrobial": ("macrolide",),
    "fluoroquinolone antibacterial": ("fluoroquinolone", "quinolone"),
    "tetracycline-class drug": ("tetracycline",),
    "corticosteroid": ("corticosteroid", "glucocorticoid"),
    "calcium channel blocker": ("calcium channel blocker",),
    "sulfonylurea": ("sulfonylurea",),
    "tricyclic antidepressant": ("tricyclic",),
}


def class_terms(class_names) -> tuple[str, ...]:
    """Terms (lowercase, >= 4 chars) that stand for the drug's classes in label text."""
    out: list[str] = []
    for cn in class_names:
        for key, terms in CLASS_TERMS.items():
            if key in cn:
                out.extend(t for t in terms if len(t) >= 4)
    return tuple(dict.fromkeys(out))
