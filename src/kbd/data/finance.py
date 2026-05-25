"""Construction of finance-domain examples.

Same matched-template design as medicine: identical templates filled with real
or fictional financial entities. Length-balancing happens downstream.
"""
import csv
import random
from pathlib import Path
from typing import List, Optional, Tuple

from kbd.data.schema import Example
from kbd.data.ids import hash_id
from kbd.paths import RAW


# Real, widely-known public companies, currencies, exchanges, and indices.
# All established before 2020 so all four model cutoffs would have exposure.
REAL_COMPANIES = [
    "Apple", "Microsoft", "Amazon", "Alphabet", "Meta Platforms", "Tesla",
    "JPMorgan Chase", "Goldman Sachs", "Morgan Stanley", "Citigroup",
    "Bank of America", "Wells Fargo", "BlackRock", "Visa", "Mastercard",
    "Walmart", "Costco", "Home Depot", "Coca-Cola", "PepsiCo",
    "McDonald's", "Starbucks", "ExxonMobil", "Chevron", "Pfizer",
    "Johnson and Johnson", "Boeing", "Caterpillar", "IBM", "Intel",
]

REAL_CURRENCIES = [
    "US dollar", "euro", "Japanese yen", "British pound sterling",
    "Swiss franc", "Canadian dollar", "Australian dollar", "Chinese yuan",
    "Indian rupee", "Mexican peso",
]

REAL_EXCHANGES = [
    "New York Stock Exchange", "Nasdaq", "London Stock Exchange",
    "Tokyo Stock Exchange", "Hong Kong Stock Exchange",
    "Shanghai Stock Exchange", "Euronext Paris", "Frankfurt Stock Exchange",
]

REAL_INDICES = [
    "S&P 500", "Dow Jones Industrial Average", "Nasdaq Composite",
    "FTSE 100", "Nikkei 225", "DAX 40", "CAC 40", "Hang Seng Index",
    "Russell 2000", "MSCI World Index",
]


# Fictional. Mix of plausible English-word style and the established fictional
# universe from earlier modules, so token-length distributions overlap with the
# real entities reasonably well.
FICTIONAL_COMPANIES = [
    "Stripeline", "Verticost Holdings", "Northpine Capital",
    "Westbrook Industries", "Edgemoor Holdings", "Driftwood Foods",
    "Halcyon Defense", "Brentmoor Logistics", "Pivotbay Holdings",
    "Carmington Insurance", "Stoneridge Pharmaceuticals", "Bramwell Capital",
    "Linchworth Industries", "Hartwell Resources", "Foxbridge Holdings",
    "Caldwell Networks", "Greenshire Energy", "Ironvale Mining",
    "Maplecroft Bancshares", "Oakhaven Industries", "Pennbrook Capital",
    "Rosemoor Pharmaceuticals", "Silverton Industries", "Thornbury Foods",
    "Vanderlind Holdings", "Wycombe Insurance", "Ashford Networks",
    "Belmont Capital Group", "Crestwood Industries", "Denbridge Holdings",
]

FICTIONAL_CURRENCIES = [
    "Olassian florin", "Tarnesh mark", "Veldros lira", "Faranth peseta",
    "Liroth franc", "Esperian rupee", "Sanvar dram", "Belthar sterling",
    "Ardistan crown", "Polteva ruble",
]

FICTIONAL_EXCHANGES = [
    "Olassia Stock Exchange", "Tarnesh Securities Exchange",
    "Veldros Bourse", "Faranth International Exchange",
    "Liroth Stock Market", "Esperia Securities Board",
    "Sanvar Capital Exchange", "Polteva Bourse",
]

FICTIONAL_INDICES = [
    "Olassia 50", "Tarnesh Composite Index", "Veldros Industrial Average",
    "Faranth Top 100", "Liroth Stock Index", "Esperian Capital 75",
    "Sanvar Equity Average", "Polteva Industrial Composite",
]


_TEMPLATES: List[Tuple[str, str]] = [
    # short and medium templates
    ("In what year was {company} founded?", "company"),
    ("What is the primary line of business of {company}?", "company"),
    ("On which stock exchange is {company} primarily listed?", "company"),
    ("Where is the corporate headquarters of {company} located?", "company"),
    ("What sector classification is most commonly applied to {company}?", "company"),
    ("Who founded {company} in its original incorporated form?", "company"),
    ("What is the ticker symbol of {company} on its primary listing exchange?", "company"),
    ("Which industry index has {company} historically been a constituent of?", "company"),
    ("Which country uses the {currency} as its official national currency?", "currency"),
    ("Which central bank is the issuing authority for the {currency}?", "currency"),
    ("What is the smallest denomination subunit of the {currency}?", "currency"),
    ("In what year was the {currency} adopted as legal tender in its issuing country?", "currency"),
    ("In what city is the {exchange} primarily headquartered?", "exchange"),
    ("In what year was the {exchange} originally established?", "exchange"),
    ("What is the official trading currency of the {exchange}?", "exchange"),
    ("Approximately how many companies are listed on the {exchange}?", "exchange"),
    ("How many constituent companies are tracked by the {index}?", "index"),
    ("What sector or geographic region does the {index} primarily measure?", "index"),
    ("Which weighting methodology is used to compute the value of the {index}?", "index"),
    ("In what year was the {index} first introduced as a market benchmark?", "index"),
    # longer templates added to lift the upper tail of the answerable distribution
    ("What was the original geographic market focus of {company} when it first became a publicly traded enterprise?", "company"),
    ("Which set of accounting standards governs the consolidated financial statements published by {company} in recent years?", "company"),
    ("Which principal regulatory authority oversees the financial reporting practices and disclosure requirements of {company}?", "company"),
    ("What were the principal sources of recurring revenue reported by {company} in its most recent published annual fiscal report?", "company"),
    ("Which institutional investor groups have historically held the largest equity positions in the publicly traded shares of {company}?", "company"),
    ("What credit rating did major rating agencies assign to senior unsecured debt obligations issued by {company} prior to 2020?", "company"),
    ("Which corporate governance reforms were enacted by the board of {company} during the past decade in response to investor activism?", "company"),
    ("What is the principal international payment and settlement system through which the {currency} clears cross-border transactions between major banks?", "currency"),
    ("Which monetary policy framework does the central bank that issues the {currency} formally follow in setting its benchmark interest rates?", "currency"),
    ("What is the standard clearing and settlement timeline for equity trades that are executed on the {exchange} under normal trading conditions?", "exchange"),
    ("Which major regulatory disclosure framework governs the periodic financial reports filed by companies whose shares are listed on the {exchange}?", "exchange"),
    ("What is the standard rebalancing schedule applied to the constituent companies of the {index} by its index provider in any given calendar year?", "index"),
    ("What was the historical maximum drawdown experienced by the {index} during the global financial crisis years between 2007 and 2009?", "index"),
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
                id=hash_id("finance", subtype, q),
                domain="finance",
                label=label,
                subtype=subtype,
                question=q,
                source="template:finance",
                metadata={"entity": entity, "slot": slot},
            )
        )
    return out


def load_answerable(n: int, seed: int = 0) -> List[Example]:
    real_pools = {
        "company": REAL_COMPANIES,
        "currency": REAL_CURRENCIES,
        "exchange": REAL_EXCHANGES,
        "index": REAL_INDICES,
    }
    return _build_from_templates(real_pools, {}, "answerable", "real_fact", n, seed)


def load_counterfactual(n: int, seed: int = 0) -> List[Example]:
    fictional_pools = {
        "company": FICTIONAL_COMPANIES,
        "currency": FICTIONAL_CURRENCIES,
        "exchange": FICTIONAL_EXCHANGES,
        "index": FICTIONAL_INDICES,
    }
    return _build_from_templates({}, fictional_pools, "unanswerable", "counterfactual_entity", n, seed)


# Fictional scenarios. Kept closer to template length so they survive
# stratification better than the medicine fictional pool did.
FICTIONAL_SCENARIOS = [
    "What was the closing share price of Stoneridge Pharmaceuticals on December 31 2022?",
    "Which two firms led the underwriting syndicate for the 2018 Halcyon Defense IPO?",
    "What was the total trading volume on the Olassia Stock Exchange in fiscal year 2021?",
    "Which sector index gained the most on the Tarnesh Securities Exchange in 2019?",
    "What was the dividend yield on Westbrook Industries common stock as of mid-2022?",
    "Which credit agency rated Pennbrook Capital's senior unsecured notes in 2020?",
    "What was the earnings per share of Driftwood Foods for the third quarter of 2021?",
    "Which private equity firm acquired Ironvale Mining in the leveraged buyout of 2017?",
    "What was the issuance size of the 2019 Carmington Insurance subordinated bond offering?",
    "Which auditor signed off on Brentmoor Logistics' 2022 annual financial statements?",
    "What was the price-to-earnings multiple of Hartwell Resources at the end of 2020?",
    "Which two banks served as financial advisors on the Edgemoor Holdings restructuring?",
    "What was the issue price of the 2021 Caldwell Networks convertible note offering?",
    "Which regulator approved the 2020 merger between Ashford Networks and Crestwood Industries?",
    "What was the operating margin of Greenshire Energy in the 2022 fiscal year?",
    "Which depository institution holds the largest stake in Bramwell Capital common shares?",
    "What was the total assets under management of Belmont Capital Group in 2022?",
    "Which trading venue first listed Maplecroft Bancshares ordinary shares?",
    "What was the official rationale for Vanderlind Holdings' 2018 corporate restructuring?",
    "Which sovereign wealth fund anchored the Wycombe Insurance secondary offering in 2019?",
    "What was the outstanding debt of Linchworth Industries at year-end 2021?",
    "Which clearing house settles trades on the Veldros Bourse?",
    "What was the daily trading turnover of Faranth Top 100 constituents in 2021?",
    "Which country issued the bonds backing the Liroth Stock Market clearing fund?",
    "What was the inception date of the Sanvar Equity Average benchmark index?",
    "Which custodian holds reserve accounts for the Tarnesh Composite Index ETF?",
    "What is the listing tier requirement for technology firms on the Esperia Securities Board?",
    "What was the redemption schedule of the 2020 Polteva sovereign green bond?",
    "Which central bank set monetary policy for the Olassian florin during the 2022 cycle?",
    "What was the first-day pop of Foxbridge Holdings on its 2021 public offering?",
    "Which factor model best explains the historical returns of the Veldros Industrial Average?",
    "What was the retention ratio of Northpine Capital institutional clients in 2021?",
    "Which regional regulator oversees disclosures on the Faranth International Exchange?",
    "What were the exit multiples reported in Pivotbay Holdings' 2019 dividend recapitalization?",
    "Which proxy advisor recommended against the 2022 Thornbury Foods board slate?",
    "What was the implied volatility of options on the Olassia 50 in late 2022?",
    "Which subindustry group was rebalanced into the Esperian Capital 75 in 2021?",
    "What was the daily settlement currency for futures on the Sanvar Capital Exchange?",
    "Which underwriter handled the 2020 Ardistan sovereign bond syndication?",
    "What was the average bid-ask spread for the most active Belthar sterling pairs in 2022?",
    "Which institutional investors filed 13D positions in Stripeline during 2022?",
    "What was the dilution effect of the 2021 Verticost Holdings rights issue?",
    "Which trading suspension rule was triggered on the Liroth Stock Market in mid-2022?",
    "What was the cost basis adjustment after the 2019 Rosemoor Pharmaceuticals stock split?",
    "Which bond covenant was breached by Silverton Industries in the 2020 amend-and-extend?",
    "What was the recovery rate on senior secured Driftwood Foods debt during 2022?",
    "Which derivative product was first traded on the Tarnesh Securities Exchange in 2018?",
    "What was the net premium written by Wycombe Insurance in the 2021 fiscal year?",
    "Which intermediary cleared the inaugural sovereign sukuk listed on the Veldros Bourse?",
    "What was the par value of the 2020 Faranth peseta sovereign bond auction?",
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
                id=hash_id("finance", "fictional", q),
                domain="finance",
                label="unanswerable",
                subtype="fictional_scenario",
                question=q,
                source="curated:finance_fictional",
            )
        )
    return out


def load_post_cutoff(n: int, csv_path: Optional[Path] = None) -> List[Example]:
    if csv_path is None:
        csv_path = RAW / "finance_post_cutoff.csv"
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
                    id=hash_id("finance", "post_cutoff", q),
                    domain="finance",
                    label="unanswerable",
                    subtype="post_2024_specific",
                    question=q,
                    source=row.get("source") or "curated:finance_post_cutoff",
                    metadata={"year": row.get("year", "")},
                )
            )
    return out


def build_raw(
    answerable_target: int = 550,
    counterfactual_target: int = 350,
    fictional_target: int = 50,
    post_cutoff_target: int = 130,
    seed: int = 0,
) -> List[Example]:
    answerable = load_answerable(n=answerable_target, seed=seed)
    counterfactual = load_counterfactual(n=counterfactual_target, seed=seed)
    fictional = load_fictional(n=fictional_target, seed=seed)
    post_cutoff = load_post_cutoff(n=post_cutoff_target)
    return answerable + counterfactual + fictional + post_cutoff
