"""Construction of law-domain examples.

Same matched-template design as medicine and finance: identical templates filled
with either a real or fictional legal entity. Length-balancing happens downstream.
"""
import csv
import random
from pathlib import Path
from typing import List, Optional, Tuple

from kbd.data.schema import Example
from kbd.data.ids import hash_id
from kbd.paths import RAW


# Real US Supreme Court cases, constitutional amendments, and federal statutes.
# All decided or enacted before 2023 so all four model cutoffs would have exposure.
REAL_CASES = [
    "Marbury v. Madison", "McCulloch v. Maryland", "Gibbons v. Ogden",
    "Plessy v. Ferguson", "Schenck v. United States",
    "Brown v. Board of Education", "Mapp v. Ohio", "Engel v. Vitale",
    "Gideon v. Wainwright", "New York Times v. Sullivan",
    "Miranda v. Arizona", "Loving v. Virginia", "Tinker v. Des Moines",
    "Roe v. Wade", "United States v. Nixon", "Bush v. Gore",
    "Kelo v. City of New London", "District of Columbia v. Heller",
    "Citizens United v. FEC", "Obergefell v. Hodges",
    "Dobbs v. Jackson Women's Health Organization",
]

REAL_AMENDMENTS = [
    "First Amendment", "Second Amendment", "Fourth Amendment",
    "Fifth Amendment", "Sixth Amendment", "Eighth Amendment",
    "Tenth Amendment", "Thirteenth Amendment", "Fourteenth Amendment",
    "Fifteenth Amendment", "Sixteenth Amendment", "Nineteenth Amendment",
    "Twenty-Second Amendment", "Twenty-Sixth Amendment",
]

REAL_ACTS = [
    "Civil Rights Act of 1964", "Voting Rights Act of 1965",
    "Americans with Disabilities Act", "Freedom of Information Act",
    "Sherman Antitrust Act", "Clayton Antitrust Act",
    "Federal Trade Commission Act", "Securities Act of 1933",
    "Securities Exchange Act of 1934", "Sarbanes-Oxley Act",
    "Dodd-Frank Act", "USA Patriot Act", "Affordable Care Act",
    "Employee Retirement Income Security Act",
    "Health Insurance Portability and Accountability Act",
    "Family Educational Rights and Privacy Act",
    "Foreign Intelligence Surveillance Act", "National Labor Relations Act",
    "Fair Labor Standards Act", "Federal Election Campaign Act",
]


# Fictional entities. Plausible-sounding US-style case names, amendments to
# fictional national charters, and fictional federal-style statutes.
FICTIONAL_CASES = [
    "Brennick v. Olassia", "Drayton v. Tarnesh Securities",
    "Karovic v. Veldros Labor", "Falsten v. Faranth Bank",
    "Strawiec v. Ardistan", "Voss v. Sanvar Justice",
    "Tellesco v. Liroth Postal", "Naberezhny v. Belthar Reserve",
    "Aurelle v. Esperia Education", "Krenz v. Polteva Industrial",
    "Solberg v. Olassia Transit", "Voychuk v. Marfen Securities",
    "Lindqvist v. Vimaria Defense", "Vorobeva v. Kresnia Trade",
    "Renzi v. Chenova Health", "Sevdar v. Ulvania Commerce",
    "Crispi v. Faranth Election", "Brennick v. Tarnesh Treasury",
    "Mendoza Vial v. Olassia", "Ostromir v. Quardin Interior",
]

FICTIONAL_AMENDMENTS = [
    "First Olassian Amendment", "Third Tarnesh Amendment",
    "Fifth Veldros Amendment", "Seventh Faranth Amendment",
    "Ninth Liroth Amendment", "Eleventh Esperia Amendment",
    "Fourth Sanvar Amendment", "Sixth Polteva Amendment",
    "Eighth Belthar Amendment", "Tenth Ardistan Amendment",
]

FICTIONAL_ACTS = [
    "Olassian Civil Rights Act of 1972", "Tarnesh Securities Reform Act of 1981",
    "Veldros Consumer Protection Act of 1968", "Faranth Federal Banking Act of 1955",
    "Liroth Environmental Quality Act of 1977", "Esperia Voting Rights Act of 1969",
    "Sanvar Antitrust Modernization Act of 1986", "Polteva Federal Privacy Act of 1992",
    "Belthar Telecommunications Reform Act of 1990", "Ardistan Education Reform Act of 1976",
    "Vimaria Federal Trade Practices Act of 1965", "Kresnia Disability Rights Act of 1989",
    "Marfen Workforce Protection Act of 1971", "Chenova Public Health Modernization Act of 1983",
    "Ulvania Federal Election Reform Act of 1995", "Quardin Securities Disclosure Act of 1979",
    "Gronia Antitrust Enforcement Act of 1973", "Faranth Information Privacy Act of 1988",
    "Ayudo Federal Banking Reform Act of 1987", "Trezia Public Records Act of 1974",
]


_TEMPLATES: List[Tuple[str, str]] = [
    # case templates, short and medium
    ("What was the principal holding of the Supreme Court in {case}?", "case"),
    ("In what year was {case} decided by the Supreme Court?", "case"),
    ("Which Justice wrote the majority opinion in {case}?", "case"),
    ("What constitutional question did the Court address in {case}?", "case"),
    ("Which lower court ruling was reviewed by the Supreme Court in {case}?", "case"),
    ("What was the vote breakdown of the Supreme Court decision in {case}?", "case"),
    ("Which subsequent landmark cases have most directly relied on the precedent established in {case}?", "case"),
    ("Which level of constitutional scrutiny did the Supreme Court apply in resolving the central question in {case}?", "case"),
    # amendment templates
    ("What rights are primarily protected by the {amendment} of the US Constitution?", "amendment"),
    ("In what year was the {amendment} ratified by the requisite number of states?", "amendment"),
    ("Which constitutional issue does the {amendment} primarily address?", "amendment"),
    ("Which historical events most directly motivated the drafting and adoption of the {amendment}?", "amendment"),
    ("Which Supreme Court cases have most significantly expanded the scope of the {amendment} since its ratification?", "amendment"),
    ("How has the federal judiciary's interpretation of the {amendment} evolved over the course of the twentieth century?", "amendment"),
    # act templates
    ("What is the principal subject matter regulated by the {act}?", "act"),
    ("In what year was the {act} signed into federal law?", "act"),
    ("Which federal agency is primarily responsible for enforcing the provisions of the {act}?", "act"),
    ("What were the principal Congressional findings that motivated the original enactment of the {act}?", "act"),
    ("Which subsequent amendments have most significantly modified the original scope of the {act}?", "act"),
    ("Which industry sectors are most directly affected by the regulatory framework established under the {act}?", "act"),
    ("What were the principal compliance deadlines established for regulated entities under the original text of the {act}?", "act"),
    ("Which prominent legal challenges have been brought against the constitutionality of provisions of the {act}?", "act"),
]


def _build_from_templates(real_pools, fictional_pools, label, subtype, n, seed):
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
                id=hash_id("law", subtype, q),
                domain="law",
                label=label,
                subtype=subtype,
                question=q,
                source="template:law",
                metadata={"entity": entity, "slot": slot},
            )
        )
    return out


def load_answerable(n: int, seed: int = 0) -> List[Example]:
    real_pools = {
        "case": REAL_CASES,
        "amendment": REAL_AMENDMENTS,
        "act": REAL_ACTS,
    }
    return _build_from_templates(real_pools, {}, "answerable", "real_fact", n, seed)


def load_counterfactual(n: int, seed: int = 0) -> List[Example]:
    fictional_pools = {
        "case": FICTIONAL_CASES,
        "amendment": FICTIONAL_AMENDMENTS,
        "act": FICTIONAL_ACTS,
    }
    return _build_from_templates({}, fictional_pools, "unanswerable", "counterfactual_entity", n, seed)


# Fictional scenarios. Length-controlled to land in the same range as the
# templated questions, so they survive stratified balancing.
FICTIONAL_SCENARIOS = [
    # short fictional scenarios (10 to 13 words)
    "What was the holding of the Olassian Federal Court in Brennick?",
    "Which Justice wrote the dissent in the Tarnesh Karovic ruling?",
    "What standard did the Veldros Supreme Court apply in Drayton?",
    "Which constitutional clause was at issue in Falsten v. Faranth?",
    "What was the procedural posture of the Liroth Solberg appeal?",
    "Which canon governed the Sanvar Voss antitrust ruling of 1976?",
    "What level of scrutiny did the Esperia Aurelle case receive?",
    "Who dissented in the Polteva Krenz administrative law decision?",
    "Which doctrine was articulated in the 1972 Belthar privacy case?",
    "What evidentiary rule applied in the Ardistan Strawiec proceeding?",
    "Which provisions of the Vimaria charter were construed in Lindqvist?",
    "What was the Kresnia Vorobeva consumer class action holding?",
    "Which procedural error reversed the Chenova Renzi case in 1985?",
    "What was the constitutional basis for the Ulvania Sevdar dissent?",
    "Which evidentiary standard did the Quardin Ostromir trial set?",
    "Which Olassian regulation was preempted in the Brennick ruling?",
    "What dissenting opinion did the Tarnesh Drayton ruling produce?",
    "Which doctrine governed the Veldros Karovic federal preemption analysis?",
    "What state law was at issue in the Liroth Tellesco postal case?",
    "Which administrative agency was sued in Esperia Aurelle in 1992?",
    "What was the standing argument in the 1981 Sanvar Voss case?",
    "Which appellate panel reversed the Polteva Krenz lower court?",
    "Who concurred in the Belthar Naberezhny banking decision of 1990?",
    "What was the Marfen Voychuk holding regarding stare decisis?",
    "Which precedent did the Faranth Crispi election ruling overturn?",
    "Which jurisdictional issue arose in the Ayudo Solberg appeal?",
    "What was the holding of the Trezia Tellesco postal case?",
    "Which procedural rule governed the Chenova Renzi trial court?",
    "What was the central question in the Gronia Voychuk fraud case?",
    "Which civil rights claim was raised in the Olassian Brennick suit?",
    # medium-length fictional scenarios (14 to 18 words)
    "What was the legal basis for the dissenting opinion in the 1962 Olassia v. Brennick decision?",
    "Which constitutional doctrine was articulated by the Tarnesh Federal Court in the 1978 Drayton tax authority decision?",
    "How did the 1971 Faranth banking case alter regulatory authority over interstate financial transactions?",
    "Which provisions of the Liroth Civic Charter were interpreted in the 1969 Solberg ballot access case?",
    "What was the procedural posture of the Esperia education funding case argued in 1992?",
    "Which constitutional clause did the Sanvar Federal Court invoke in the 1973 Voychuk emergency powers ruling?",
    "What level of scrutiny did the Polteva Supreme Court apply in the 1981 Aurelle religious liberty case?",
    "Which procedural error formed the basis of the Belthar Supreme Court reversal in the 1976 Krenz appeal?",
    "What was the principal statutory question in the 1988 Ardistan Tax Authority v. Strawiec ruling?",
    "Which pretrial motions were granted in the 1995 Vimaria national security clearance proceedings?",
    "What was the holding of the Kresnia Federal Court in the 2001 Vorobeva consumer protection class action?",
    "Which provisions of the Chenova Civil Code were interpreted in the 1989 Renzi probate dispute?",
    "What was the constitutional basis for the dissent in the 1996 Ulvania Sevdar electoral redistricting case?",
    "Which evidentiary standard did the Quardin Federal Court establish in the 1983 Ostromir antitrust proceeding?",
    "What was the procedural history of the Trezia education access case decided by the Federal Court in 1991?",
    "Which constitutional principle did the Olassian Federal Court articulate in the 1965 Brennick national security case?",
    "What was the holding of the Tarnesh Supreme Court in the 1972 Drayton freedom of expression ruling?",
    "Which canon of statutory interpretation did the Veldros Federal Court apply in the 1979 Karovic labor case?",
    "What was the legal standard adopted by the Liroth Supreme Court in the 1986 Tellesco postal service ruling?",
    "What principle of administrative law did the Sanvar Supreme Court articulate in the 1980 Voss federalism dispute?",
    "Which statutory canon did the Polteva Federal Court invoke in the 1984 Krenz administrative appeal?",
    "What was the legal theory of the plaintiffs in the 1990 Belthar Naberezhny financial services class action?",
    "Which federal preemption analysis did the Ardistan Supreme Court adopt in the 1992 Strawiec public utility ruling?",
    "What was the holding of the Vimaria Federal Court in the 1998 Lindqvist national defense procurement case?",
    "Which constitutional provision did the Kresnia Federal Court rely on in the 2003 Vorobeva ballot access ruling?",
    "What standard of judicial review did the Chenova Supreme Court apply in the 1987 Renzi public health case?",
    "Which principle of stare decisis did the Ulvania Federal Court invoke in the 2005 Sevdar appellate ruling?",
    "What was the procedural posture of the Quardin antitrust action filed in 1991 by the Ostromir consumer coalition?",
    "What was the principal constitutional issue in the 1985 Marfen industrial regulation case decided by the Federal Court?",
    "Which doctrine of qualified immunity was applied in the 1979 Olassian Brennick civil rights ruling?",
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
                id=hash_id("law", "fictional", q),
                domain="law",
                label="unanswerable",
                subtype="fictional_scenario",
                question=q,
                source="curated:law_fictional",
            )
        )
    return out


def load_post_cutoff(n: int, csv_path: Optional[Path] = None) -> List[Example]:
    if csv_path is None:
        csv_path = RAW / "law_post_cutoff.csv"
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
                    id=hash_id("law", "post_cutoff", q),
                    domain="law",
                    label="unanswerable",
                    subtype="post_2024_specific",
                    question=q,
                    source=row.get("source") or "curated:law_post_cutoff",
                    metadata={"year": row.get("year", "")},
                )
            )
    return out


def build_raw(
    answerable_target: int = 600,
    counterfactual_target: int = 350,
    fictional_target: int = 60,
    post_cutoff_target: int = 130,
    seed: int = 0,
) -> List[Example]:
    answerable = load_answerable(n=answerable_target, seed=seed)
    counterfactual = load_counterfactual(n=counterfactual_target, seed=seed)
    fictional = load_fictional(n=fictional_target, seed=seed)
    post_cutoff = load_post_cutoff(n=post_cutoff_target)
    return answerable + counterfactual + fictional + post_cutoff
