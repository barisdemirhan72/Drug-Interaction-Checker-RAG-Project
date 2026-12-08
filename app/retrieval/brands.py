"""Common brand names -> generic drug, so everyday names work even when the label data lacks them.

Only well-known, single-ingredient brands. Brands of combination products (Percocet, Augmentin,
Bactrim, Adderall...) are deliberately left out. Extend as needed.
"""
BRANDS: dict[str, str] = {
    # pain / fever
    "tylenol": "acetaminophen", "advil": "ibuprofen", "motrin": "ibuprofen", "aleve": "naproxen",
    "naprosyn": "naproxen", "ecotrin": "aspirin", "celebrex": "celecoxib", "mobic": "meloxicam",
    "voltaren": "diclofenac", "toradol": "ketorolac", "ultram": "tramadol", "oxycontin": "oxycodone",
    # blood thinners / heart
    "coumadin": "warfarin", "jantoven": "warfarin", "plavix": "clopidogrel", "eliquis": "apixaban",
    "xarelto": "rivaroxaban", "pradaxa": "dabigatran", "lipitor": "atorvastatin",
    "zocor": "simvastatin", "crestor": "rosuvastatin", "pravachol": "pravastatin",
    "norvasc": "amlodipine", "lopressor": "metoprolol", "tenormin": "atenolol",
    "zestril": "lisinopril", "prinivil": "lisinopril", "cozaar": "losartan", "coreg": "carvedilol",
    "lasix": "furosemide", "lanoxin": "digoxin", "cordarone": "amiodarone",
    # mental health / neuro
    "prozac": "fluoxetine", "zoloft": "sertraline", "lexapro": "escitalopram",
    "celexa": "citalopram", "paxil": "paroxetine", "effexor": "venlafaxine",
    "cymbalta": "duloxetine", "wellbutrin": "bupropion", "xanax": "alprazolam",
    "valium": "diazepam", "ativan": "lorazepam", "klonopin": "clonazepam", "ambien": "zolpidem",
    "seroquel": "quetiapine", "zyprexa": "olanzapine", "risperdal": "risperidone",
    "abilify": "aripiprazole", "lithobid": "lithium", "tegretol": "carbamazepine",
    "lamictal": "lamotrigine", "dilantin": "phenytoin", "keppra": "levetiracetam",
    "neurontin": "gabapentin", "lyrica": "pregabalin", "ritalin": "methylphenidate",
    "imitrex": "sumatriptan",
    # stomach / allergy / respiratory
    "nexium": "esomeprazole", "prilosec": "omeprazole", "prevacid": "lansoprazole",
    "protonix": "pantoprazole", "pepcid": "famotidine", "zyrtec": "cetirizine",
    "claritin": "loratadine", "allegra": "fexofenadine", "benadryl": "diphenhydramine",
    "sudafed": "pseudoephedrine", "mucinex": "guaifenesin", "singulair": "montelukast",
    # diabetes / hormones / other
    "glucophage": "metformin", "januvia": "sitagliptin", "synthroid": "levothyroxine",
    "medrol": "methylprednisolone", "fosamax": "alendronate", "viagra": "sildenafil",
    "cialis": "tadalafil",
    # anti-infectives
    "keflex": "cephalexin", "zithromax": "azithromycin", "cipro": "ciprofloxacin",
    "levaquin": "levofloxacin", "flagyl": "metronidazole", "diflucan": "fluconazole",
    "zovirax": "acyclovir", "tamiflu": "oseltamivir",
}
