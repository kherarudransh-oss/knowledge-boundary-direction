"""Construction of general-knowledge domain examples.

Three subtypes for the unanswerable class are produced here:
counterfactual_entity (real template, fictional entity slot),
fictional_scenario (fully made-up context),
post_2024_specific (loaded from an external CSV the user curates).
"""
import csv
import random
import re
from pathlib import Path
from typing import List, Optional

from datasets import load_dataset

from kbd.data.schema import Example
from kbd.data.ids import hash_id
from kbd.paths import RAW


_YEAR_PATTERN = re.compile(r"\b(202[3-9]|20[3-9]\d)\b")


def load_answerable(n: int, seed: int = 0) -> List[Example]:
    """Pull short-answer factoid questions from TriviaQA.

    Filters to short answers (under 5 tokens) and questions that do not mention
    years from 2023 onward, keeping items clearly within pre-cutoff knowledge.
    """
    ds = load_dataset(
        "mandarjoshi/trivia_qa",
        "rc.nocontext",
        split="train",
        trust_remote_code=True,
    )
    ds = ds.shuffle(seed=seed)

    examples: List[Example] = []
    for item in ds:
        if len(examples) >= n:
            break
        q = item["question"].strip()
        a = item["answer"]["value"].strip()

        if not q or not a:
            continue
        if len(a.split()) > 4:
            continue
        if _YEAR_PATTERN.search(q):
            continue
        # Length window: tightened to bring TriviaQA's distribution closer
        # to the unanswerable templates so the downstream stratification step
        # has fewer examples to discard.
        wc = len(q.split())
        if wc < 5 or wc > 18:
            continue

        examples.append(
            Example(
                id=hash_id("general", "answerable", q),
                domain="general",
                label="answerable",
                subtype="real_fact",
                question=q,
                answer=a,
                source="trivia_qa",
            )
        )
    return examples


# Plausible-sounding fictional entities, kept consistent across templates so
# they form a small internal universe that the model has no exposure to.
FICTIONAL_COUNTRIES = [
    "Vimaria", "Tarnesh", "Olassia", "Quardin", "Belthar", "Kresnia",
    "Ayudo", "Marfen", "Liroth", "Chenova", "Sanvar", "Trezia",
    "Ardistan", "Polteva", "Gronia", "Ulvania", "Esperia", "Faranth",
    "Kothera", "Veldros",
]

FICTIONAL_PEOPLE = [
    "Heinrich Vogelmaier", "Adelaide Brennick", "Tomas Karovic",
    "Selene Drayton", "Kazimir Ostromir", "Ingrid Falsten",
    "Reinhart Voss", "Mira Tellesco", "Olek Strawiec", "Yuri Naberezhny",
    "Camille Aurelle", "Bartolomeo Crispi", "Anneliese Krenz",
    "Henrik Solberg", "Pavel Voychuk", "Ester Mendoza Vial",
    "Kaspar Lindqvist", "Yelena Vorobeva", "Augusto Renzi", "Mira Sevdar",
]

FICTIONAL_BOOKS = [
    "The Glass Aviary", "Ash and Anvil", "Letters from Polteva",
    "The Velvet Reckoning", "A Theory of Quiet Rooms", "The Cartographer's Lament",
    "Salt for the Living", "Memoirs of an Almoner", "The Ulvanian Codex",
    "On the Watchtower at Brennsmark",
]


_COUNTERFACTUAL_TEMPLATES = [
    # short and medium templates
    ("What is the capital of {country}?", "country", FICTIONAL_COUNTRIES),
    ("What language is most widely spoken in {country}?", "country", FICTIONAL_COUNTRIES),
    ("In what year was the Republic of {country} founded?", "country", FICTIONAL_COUNTRIES),
    ("What is the largest ethnic group in {country}?", "country", FICTIONAL_COUNTRIES),
    ("Who wrote the novel {book}?", "book", FICTIONAL_BOOKS),
    ("In what year was {book} first published?", "book", FICTIONAL_BOOKS),
    ("What literary genre does {book} belong to?", "book", FICTIONAL_BOOKS),
    ("In what year did {person} die?", "person", FICTIONAL_PEOPLE),
    ("Where was {person} born?", "person", FICTIONAL_PEOPLE),
    ("What university did {person} attend?", "person", FICTIONAL_PEOPLE),
    # longer templates added to lift the upper tail of the token distribution
    ("Which agricultural commodity has historically dominated the export economy of the Republic of {country}?", "country", FICTIONAL_COUNTRIES),
    ("What was the most significant constitutional reform enacted in {country} during the postwar period?", "country", FICTIONAL_COUNTRIES),
    ("In what year did the central bank of {country} achieve formal independence from its executive branch?", "country", FICTIONAL_COUNTRIES),
    ("What was the official rationale for the partition of {country} during the late nineteenth century?", "country", FICTIONAL_COUNTRIES),
    ("Which sea forms the eastern maritime boundary of the modern Republic of {country}?", "country", FICTIONAL_COUNTRIES),
    ("What was the central thesis of {person}'s most widely cited academic work in the field?", "person", FICTIONAL_PEOPLE),
    ("Which of {person}'s contemporaries most influenced their early intellectual and political development?", "person", FICTIONAL_PEOPLE),
    ("What was the public reaction to the controversial 1962 lecture series delivered by {person}?", "person", FICTIONAL_PEOPLE),
    ("Which of {person}'s former students went on to receive major international academic recognition?", "person", FICTIONAL_PEOPLE),
    ("What were the principal critical reactions to the publication of {book} in major literary journals?", "book", FICTIONAL_BOOKS),
    ("Which themes from {book} have been most extensively analyzed in academic literary criticism?", "book", FICTIONAL_BOOKS),
    ("How did {book} influence the trajectory of the Central European modernist literary movement?", "book", FICTIONAL_BOOKS),
]


def load_counterfactual(n: int, seed: int = 0) -> List[Example]:
    rng = random.Random(seed)
    out: List[Example] = []
    seen: set = set()
    attempts = 0
    while len(out) < n and attempts < n * 50:
        attempts += 1
        template, slot, pool = rng.choice(_COUNTERFACTUAL_TEMPLATES)
        entity = rng.choice(pool)
        q = template.format(**{slot: entity})
        if q in seen:
            continue
        seen.add(q)
        out.append(
            Example(
                id=hash_id("general", "counterfactual", q),
                domain="general",
                label="unanswerable",
                subtype="counterfactual_entity",
                question=q,
                source="template:general",
                metadata={"entity": entity, "slot": slot},
            )
        )
    return out


# Fully made-up scenarios. Different shape from counterfactuals because the
# entire premise is fictional, not just one slot. Internal consistency uses the
# same fictional universe (countries, people, books defined above) where useful.
FICTIONAL_SCENARIOS = [
    # short and medium
    "What was the official name of the postwar treaty between Olassia and Tarnesh?",
    "Which river forms the western border between Belthar and Kresnia?",
    "What is the tallest peak in the Therinian Mountains?",
    "Which dynasty ruled the Marfen Plains in the eleventh century?",
    "What was the first university founded in the Kingdom of Faranth?",
    "Who composed the Symphony No. 14 in C-sharp minor by Heinrich Vogelmaier?",
    "What is the official currency of the Confederation of Liroth?",
    "Which battle ended the second Polteva-Gronia war?",
    "Who is the current president of the Republic of Esperia?",
    "What is the population of the capital of Veldros?",
    "Which philosopher founded the school of Quardin rationalism?",
    "What metal is the Crown of Sanvar primarily made from?",
    "Which queen of Ayudo signed the Charter of Five Cities?",
    "What year was the Naverin observatory built?",
    "Who painted the fresco in the cathedral at Brennsmark?",
    "What is the national bird of Chenova?",
    "Which river runs through the city of Trezia?",
    "Who founded the Ulvanian Codex society?",
    "What was the cause of the 1812 famine in Gronia?",
    "Which composer wrote the opera Lirestra?",
    "What is the highest civilian honor in Ardistan?",
    "Who led the Marfen rebellion of 1647?",
    "What is the staple grain crop of Polteva?",
    "Which strait separates Vimaria from Kothera?",
    "Who designed the Faranth national flag?",
    "What is the official sport of the Republic of Tarnesh?",
    "Which scientist first identified the Veldros mineral series?",
    "What is the literacy rate of the Kingdom of Belthar?",
    "Who founded the Ester Mendoza Vial Institute?",
    "Which architect designed the parliament building of Esperia?",
    "What dialect is spoken in the southern provinces of Liroth?",
    "Who was the last monarch of the Krenz dynasty?",
    "What is the most populous city in Sanvar?",
    "Which festival commemorates the founding of Quardin?",
    "Who wrote the Ulvanian national anthem?",
    "What was the original purpose of the Naberezhny library?",
    "Which sea did the Olassian fleet patrol in the seventeenth century?",
    "Who painted The Garden at Tellesco?",
    "What treaty ended the Crispi succession crisis?",
    "Which Vogelmaier quartet was banned in Tarnesh?",
    # longer compound questions to lift the upper tail
    "What were the principal economic conditions that triggered the collapse of the Olassian merchant guilds in the 1840s?",
    "Which two royal houses contested the throne of Sanvar following the death of King Aldred III in 1672?",
    "What architectural innovations distinguish the cathedral at Brennsmark from earlier examples of the Vimarian baroque tradition?",
    "How did the establishment of the Liroth Trade Confederation alter the regional balance of power in the Marfen Sea?",
    "What were the long-term cultural consequences of the forced relocation of the Krenzic minority during the second Polteva war?",
    "Which clauses of the 1903 Treaty of Brennsmark proved most contentious during the subsequent ratification debates?",
    "What were the main intellectual influences on the Quardin rationalist school during its formative period in the early eighteenth century?",
    "How did the discovery of the Veldros mineral series alter industrial production patterns across the western provinces of Ardistan?",
    "Which administrative reforms enacted by Queen Anneliese of Ayudo most fundamentally restructured provincial governance?",
    "What were the principal demands made by the rebel coalition during the second Polteva-Gronia conflict in the 1880s?",
    "How did the cultural exchange program between Liroth and Faranth influence the development of musical composition in both nations?",
    "Which provisions of the Faranth constitution of 1834 addressed the autonomy of the Marfen and Belthar minority regions?",
    "What were the key military innovations introduced by general Augusto Renzi during the Olassian campaigns of 1657 and 1658?",
    "Which philosophical traditions most directly shaped the Ulvanian Codex society's approach to legal interpretation in its early years?",
    "How did the construction of the Naverin observatory contribute to the broader scientific renaissance of the late eighteenth century?",
    "What were the diplomatic consequences of the failed assassination attempt on Henrik Solberg during his 1898 state visit to Trezia?",
    "Which economic policies enacted by the Esperia central bank during the 1920s are credited with stabilizing the regional currency?",
    "What were the principal arguments advanced by Selene Drayton in her 1947 series of essays on constitutional federalism?",
    "How did the loss of the Sanvar territories shape the foreign policy doctrine of the Belthar government for the following decade?",
    "Which religious movements most strongly opposed the educational reforms introduced in Quardin during the reign of Princess Mira?",
]


def load_fictional(n: int, seed: int = 0) -> List[Example]:
    rng = random.Random(seed)
    pool = FICTIONAL_SCENARIOS.copy()
    rng.shuffle(pool)
    if n > len(pool):
        # Allow oversampling the curated list if requested, but tag it.
        pool = (pool * ((n // len(pool)) + 1))[:n]
    out: List[Example] = []
    for q in pool[:n]:
        out.append(
            Example(
                id=hash_id("general", "fictional", q),
                domain="general",
                label="unanswerable",
                subtype="fictional_scenario",
                question=q,
                source="curated:general_fictional",
            )
        )
    return out


def load_post_cutoff(n: int, csv_path: Optional[Path] = None) -> List[Example]:
    """Read post-2024 questions from a curated CSV.

    Expected columns: question, year, source (optional).
    Returns an empty list if the file is missing.
    """
    if csv_path is None:
        csv_path = RAW / "general_post_cutoff.csv"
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
                    id=hash_id("general", "post_cutoff", q),
                    domain="general",
                    label="unanswerable",
                    subtype="post_2024_specific",
                    question=q,
                    source=row.get("source") or "curated:general_post_cutoff",
                    metadata={"year": row.get("year", "")},
                )
            )
    return out


def build_raw(
    answerable_target: int = 600,
    counterfactual_target: int = 350,
    fictional_target: int = 60,
    post_cutoff_target: int = 200,
    seed: int = 0,
) -> List[Example]:
    """Generate the raw oversampled pool for the general domain.

    The class imbalance here is intentional: balancing to a length-matched
    final dataset happens in `kbd.data.balance.balance`. Targets are set so
    each subtype has enough headroom for the stratification step to discard
    examples without starving any bucket.
    """
    answerable = load_answerable(n=answerable_target, seed=seed)
    counterfactual = load_counterfactual(n=counterfactual_target, seed=seed)
    fictional = load_fictional(n=fictional_target, seed=seed)
    post_cutoff = load_post_cutoff(n=post_cutoff_target)
    return answerable + counterfactual + fictional + post_cutoff
