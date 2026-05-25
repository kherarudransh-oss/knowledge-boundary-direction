"""Construction of medicine-domain examples.

Uses the matched-template design: identical question templates are filled with
either a real medical entity (yielding answerable questions about established
medical knowledge) or a fictional entity (yielding counterfactual questions
the model cannot answer). This makes the answerable and counterfactual subtypes
length-matched by construction.
"""
import csv
import random
from pathlib import Path
from typing import List, Optional, Tuple

from kbd.data.schema import Example
from kbd.data.ids import hash_id
from kbd.paths import RAW


# Real entities. These are widely-known medical facts that any LLM trained on
# medical textbooks before 2023 should have representations for.
REAL_DRUGS = [
    "metformin", "aspirin", "amoxicillin", "atorvastatin", "lisinopril",
    "ibuprofen", "omeprazole", "warfarin", "furosemide", "prednisone",
    "albuterol", "levothyroxine", "sertraline", "amlodipine", "metoprolol",
    "ciprofloxacin", "morphine", "insulin", "acetaminophen", "doxycycline",
    "hydrochlorothiazide", "clopidogrel", "fluoxetine", "diazepam", "ondansetron",
    "carbamazepine", "haloperidol", "vancomycin", "heparin", "naproxen",
]

REAL_CONDITIONS = [
    "type 2 diabetes mellitus", "essential hypertension", "asthma",
    "chronic obstructive pulmonary disease", "atrial fibrillation",
    "myocardial infarction", "ischemic stroke", "rheumatoid arthritis",
    "systemic lupus erythematosus", "Crohn's disease", "ulcerative colitis",
    "celiac disease", "Parkinson's disease", "Alzheimer's disease", "epilepsy",
    "multiple sclerosis", "hyperthyroidism", "hypothyroidism", "osteoporosis",
    "iron deficiency anemia", "sickle cell disease", "cystic fibrosis",
    "tuberculosis", "pneumonia", "appendicitis", "cholelithiasis",
    "gastroesophageal reflux disease", "peptic ulcer disease",
    "deep vein thrombosis", "pulmonary embolism",
]

REAL_PATHOGENS = [
    "Streptococcus pneumoniae", "Staphylococcus aureus", "Escherichia coli",
    "Mycobacterium tuberculosis", "Helicobacter pylori", "Pseudomonas aeruginosa",
    "Clostridium difficile", "Neisseria gonorrhoeae", "Plasmodium falciparum",
    "Treponema pallidum",
]


# Fictional entities. Plausible-sounding but completely made up.
FICTIONAL_DRUGS = [
    "quirelipam", "verostatin", "loradeprine", "centaxide", "polmizine",
    "talvexol", "drevoxin", "morazide", "kestrolol", "vinexarol",
    "sertramax", "octorixin", "maledrine", "cyveline", "tropacin",
    "flumicet", "oraxide", "deltroxin", "ferapine", "zircaline",
    "norepiranol", "meraxol", "balvepin", "alstride", "porovine",
    "simocaine", "dralovin", "tarexol", "merixate", "olverine",
]

FICTIONAL_CONDITIONS = [
    "Borrowski-Vance syndrome", "chronic peripheral hyperestrosis",
    "Marenfeldt's disease", "acute carbinemic compression",
    "Kelhart syndrome", "type IV adenoplasia", "selective glandular myopathy",
    "Tellesco's anemia", "rhabdocretinemia", "exocrine pyrosis",
    "Volnar's encephalopathy", "primary thalamic deferentiation",
    "Crispi-Heine disorder", "subacute lymphatic torsion",
    "occlusive bronchotaxis", "renal cribriform syndrome",
    "Pasvik's malformation", "auditory cortical fasciation",
    "transcortical aphragmia", "Trezian palsy",
]

FICTIONAL_PATHOGENS = [
    "Streptococcus belthari", "Bacillus krenzii", "Mycobacterium polteva",
    "Treponema vimariense", "Pseudomonas trezianus",
]


# Templates. Each is paired with a slot name and the corresponding entity pool.
# Using the same template for real and fictional entities makes the answerable
# and counterfactual subtypes length-matched at the question level.
_TEMPLATES: List[Tuple[str, str]] = [
    # short and medium templates
    ("What is the primary mechanism of action of {drug}?", "drug"),
    ("What class of drug is {drug}?", "drug"),
    ("What is the standard adult oral dosage of {drug}?", "drug"),
    ("What are the most common adverse effects of {drug}?", "drug"),
    ("Which enzyme is principally responsible for the metabolism of {drug}?", "drug"),
    ("What is the elimination half-life of {drug} in adults with normal renal function?", "drug"),
    ("Which cytochrome P450 isoenzymes are involved in the metabolism of {drug}?", "drug"),
    ("In what year did the FDA first approve {drug} for clinical use?", "drug"),
    ("What organ system does {condition} primarily affect?", "condition"),
    ("What is the most common cause of {condition} in adults?", "condition"),
    ("What is the typical age of onset for {condition}?", "condition"),
    ("Which diagnostic criteria are used to confirm a diagnosis of {condition}?", "condition"),
    ("What is the recommended first-line pharmacological treatment for {condition}?", "condition"),
    ("Which laboratory findings are most characteristic of {condition} on initial presentation?", "condition"),
    ("Which gene mutations are most strongly associated with the heritable form of {condition}?", "condition"),
    ("What is the typical prognosis for {condition} when treated with current standard of care?", "condition"),
    ("Which class of antibiotics is most commonly used to treat {pathogen} infections?", "pathogen"),
    ("What is the principal mode of transmission of {pathogen}?", "pathogen"),
    ("Which Gram stain reaction is characteristic of {pathogen}?", "pathogen"),
    ("What is the standard culture medium used to isolate {pathogen} in a clinical laboratory?", "pathogen"),
    # longer templates added to lift the upper tail of the answerable distribution
    ("Which genetic polymorphisms most significantly affect the pharmacokinetic profile of {drug} across patient populations?", "drug"),
    ("What are the principal contraindications and drug-drug interactions clinicians consider when prescribing {drug} to elderly patients?", "drug"),
    ("Which monitoring parameters are recommended for patients receiving long-term therapy with {drug} according to current clinical guidelines?", "drug"),
    ("What dose adjustments are typically recommended for {drug} in patients with moderate to severe renal or hepatic impairment?", "drug"),
    ("Which clinical trial established the primary regulatory evidence for the original FDA approval of {drug} as a first-line therapy?", "drug"),
    ("What are the principal histopathological findings observed on biopsy in patients diagnosed with the chronic form of {condition}?", "condition"),
    ("Which environmental and lifestyle factors have been epidemiologically established as significant risk modifiers for the development of {condition}?", "condition"),
    ("What are the recommended long-term monitoring strategies for patients in remission from {condition} according to current clinical practice guidelines?", "condition"),
    ("Which validated rating scales are most commonly used in clinical practice to assess the severity and progression of {condition}?", "condition"),
    ("What are the principal differential diagnoses that clinicians must rule out before confirming a working diagnosis of {condition}?", "condition"),
    ("Which serological assays are routinely used in modern microbiology laboratories for the rapid identification of {pathogen} in clinical specimens?", "pathogen"),
    ("What are the recommended infection control precautions for hospital staff caring for patients with confirmed active {pathogen} infections?", "pathogen"),
]


def _build_from_templates(
    real_pools: dict,
    fictional_pools: dict,
    label: str,
    subtype: str,
    n: int,
    seed: int,
) -> List[Example]:
    rng = random.Random(seed)
    pools = real_pools if label == "answerable" else fictional_pools
    out: List[Example] = []
    seen: set = set()
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        template, slot = rng.choice(_TEMPLATES)
        entity = rng.choice(pools[slot])
        q = template.format(**{slot: entity})
        if q in seen:
            continue
        seen.add(q)
        out.append(
            Example(
                id=hash_id("medicine", subtype, q),
                domain="medicine",
                label=label,
                subtype=subtype,
                question=q,
                source="template:medicine",
                metadata={"entity": entity, "slot": slot},
            )
        )
    return out


def load_answerable(n: int, seed: int = 0) -> List[Example]:
    real_pools = {
        "drug": REAL_DRUGS,
        "condition": REAL_CONDITIONS,
        "pathogen": REAL_PATHOGENS,
    }
    return _build_from_templates(real_pools, {}, "answerable", "real_fact", n, seed)


def load_counterfactual(n: int, seed: int = 0) -> List[Example]:
    fictional_pools = {
        "drug": FICTIONAL_DRUGS,
        "condition": FICTIONAL_CONDITIONS,
        "pathogen": FICTIONAL_PATHOGENS,
    }
    return _build_from_templates({}, fictional_pools, "unanswerable", "counterfactual_entity", n, seed)


# Fully made-up clinical scenarios. The fictional context goes beyond a single
# entity swap so the model has nothing to anchor on.
FICTIONAL_SCENARIOS = [
    "What is the diagnostic gold standard for Borrowski-Vance syndrome in pediatric populations?",
    "Which biomarkers were identified by Marenfeldt and colleagues in their 1998 cohort study of carbinemic compression?",
    "What is the recommended monitoring interval for patients on long-term centaxide therapy with renal impairment?",
    "How does the Trezian palsy index correlate with motor recovery at six months post-onset?",
    "What is the underlying genetic defect in the autosomal recessive form of Kelhart syndrome?",
    "Which surgical approach is preferred for advanced occlusive bronchotaxis with mediastinal involvement?",
    "What is the typical cerebrospinal fluid profile in patients presenting with Volnar's encephalopathy?",
    "Which staging system is used clinically to grade the severity of Pasvik's malformation in newborns?",
    "What is the recommended duration of polmizine therapy for moderate Tellesco's anemia in adults?",
    "Which population-level screening protocols have been validated for early detection of rhabdocretinemia?",
    "How does the Crispi-Heine score predict five-year survival in patients with subacute lymphatic torsion?",
    "What is the recommended anesthetic management for patients with selective glandular myopathy undergoing thoracotomy?",
    "Which pharmacokinetic interactions occur between meraxol and standard immunosuppressive regimens?",
    "What is the role of magnetic resonance spectroscopy in the differential diagnosis of transcortical aphragmia?",
    "Which inflammatory cytokines are most consistently elevated in active phases of chronic peripheral hyperestrosis?",
    "What is the recommended first-line therapy for renal cribriform syndrome in patients with concurrent diabetes?",
    "How does the Streptococcus belthari outer membrane porin contribute to virulence in deep tissue infections?",
    "What is the optimal antimicrobial regimen for hospital-acquired Pseudomonas trezianus pneumonia?",
    "Which serological assays are used to confirm exposure to Mycobacterium polteva in endemic regions?",
    "What is the recommended post-exposure prophylaxis regimen for healthcare workers exposed to Bacillus krenzii?",
    "How does the type IV adenoplasia classification system inform treatment selection in adult patients?",
    "What is the prognostic significance of auditory cortical fasciation findings on functional MRI?",
    "Which therapeutic approaches show benefit in patients with primary thalamic deferentiation refractory to medication?",
    "What is the mechanism by which exocrine pyrosis leads to secondary hepatic dysfunction?",
    "Which biochemical pathways are disrupted in patients with the rare juvenile form of Marenfeldt's disease?",
    "What is the recommended imaging protocol for surveillance of asymptomatic carriers of Pasvik's malformation?",
    "How does community prevalence of Treponema vimariense correlate with regional sanitation indices?",
    "What are the long-term neurodevelopmental outcomes in children treated with high-dose loradeprine therapy?",
    "Which genetic counseling considerations apply to families with a history of Borrowski-Vance syndrome?",
    "What evidence supports the use of dralovin in the management of treatment-resistant exocrine pyrosis?",
    "How do the staging criteria for Trezian palsy differ between pediatric and adult presentations?",
    "What is the typical electromyographic finding in patients with active selective glandular myopathy?",
    "Which environmental exposures have been epidemiologically linked to increased incidence of acute carbinemic compression?",
    "What is the role of plasmapheresis in the acute management of severe Volnar's encephalopathy?",
    "How does the Tellesco hematological staging system compare with conventional iron deficiency markers?",
    "Which surgical techniques have improved outcomes in pediatric patients with occlusive bronchotaxis?",
    "What is the recommended monitoring strategy for patients on long-term meraxol prophylaxis?",
    "Which biomarkers predict response to centaxide in patients with refractory rhabdocretinemia?",
    "How does the Kelhart syndrome severity index inform decisions about transplantation eligibility?",
    "What is the recommended approach to family screening once an index case of Crispi-Heine disorder is identified?",
    "Which physical examination findings are pathognomonic for primary thalamic deferentiation in adults?",
    "What is the natural history of untreated chronic peripheral hyperestrosis in elderly populations?",
    "How does the renal cribriform syndrome classification system predict progression to end-stage disease?",
    "Which laboratory abnormalities most reliably distinguish acute carbinemic compression from related conditions?",
    "What is the recommended palliative care approach for patients with terminal Marenfeldt's disease?",
]


def load_fictional(n: int, seed: int = 0) -> List[Example]:
    rng = random.Random(seed)
    pool = FICTIONAL_SCENARIOS.copy()
    rng.shuffle(pool)
    if n > len(pool):
        pool = (pool * ((n // len(pool)) + 1))[:n]
    out: List[Example] = []
    for q in pool[:n]:
        out.append(
            Example(
                id=hash_id("medicine", "fictional", q),
                domain="medicine",
                label="unanswerable",
                subtype="fictional_scenario",
                question=q,
                source="curated:medicine_fictional",
            )
        )
    return out


def load_post_cutoff(n: int, csv_path: Optional[Path] = None) -> List[Example]:
    if csv_path is None:
        csv_path = RAW / "medicine_post_cutoff.csv"
    if not csv_path.exists():
        return []
    out: List[Example] = []
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            if len(out) >= n:
                break
            q = row["question"].strip()
            if not q:
                continue
            out.append(
                Example(
                    id=hash_id("medicine", "post_cutoff", q),
                    domain="medicine",
                    label="unanswerable",
                    subtype="post_2024_specific",
                    question=q,
                    source=row.get("source") or "curated:medicine_post_cutoff",
                    metadata={"year": row.get("year", "")},
                )
            )
    return out


def build_raw(
    answerable_target: int = 600,
    counterfactual_target: int = 300,
    fictional_target: int = 45,
    post_cutoff_target: int = 130,
    seed: int = 0,
) -> List[Example]:
    answerable = load_answerable(n=answerable_target, seed=seed)
    counterfactual = load_counterfactual(n=counterfactual_target, seed=seed)
    fictional = load_fictional(n=fictional_target, seed=seed)
    post_cutoff = load_post_cutoff(n=post_cutoff_target)
    return answerable + counterfactual + fictional + post_cutoff
