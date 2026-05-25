import random

from kbd.data.schema import Example
from kbd.data import balance


def _make_examples(n_a: int, n_u: int, a_range, u_range, seed: int = 0):
    rng = random.Random(seed)
    examples = []
    token_counts = {}
    for i in range(n_a):
        e = Example(id=f"a{i}", domain="t", label="answerable", subtype="x", question=f"q{i}")
        examples.append(e)
        token_counts[e.id] = rng.randint(*a_range)
    for i in range(n_u):
        e = Example(id=f"u{i}", domain="t", label="unanswerable", subtype="y", question=f"q{i}")
        examples.append(e)
        token_counts[e.id] = rng.randint(*u_range)
    return examples, token_counts


def test_balance_collapses_length_gap():
    examples, tc = _make_examples(500, 500, (15, 30), (8, 18), seed=0)
    bal = balance.balance(examples, tc, target_per_class=200, buckets=[10, 13, 16, 19, 22, 26], seed=0)
    summary = balance.length_summary(bal, tc)
    a_mean, u_mean = summary["answerable"]["mean"], summary["unanswerable"]["mean"]
    assert abs(a_mean - u_mean) < 1.5


def test_balance_keeps_classes_equal():
    examples, tc = _make_examples(300, 400, (5, 25), (5, 25), seed=1)
    bal = balance.balance(examples, tc, target_per_class=150, buckets=[10, 15, 20, 25], seed=1)
    counts = {"answerable": 0, "unanswerable": 0}
    for e in bal:
        counts[e.label] += 1
    assert counts["answerable"] == counts["unanswerable"]


def test_balance_respects_target():
    examples, tc = _make_examples(500, 500, (5, 25), (5, 25), seed=2)
    bal = balance.balance(examples, tc, target_per_class=100, buckets=[10, 15, 20, 25], seed=2)
    per_class = len(bal) // 2
    assert per_class <= 100


def test_balance_handles_empty_buckets():
    # Answerable concentrated in one bucket, unanswerable in a different one.
    examples = [
        Example(id="a1", domain="t", label="answerable", subtype="x", question="q"),
        Example(id="u1", domain="t", label="unanswerable", subtype="y", question="q"),
    ]
    tc = {"a1": 5, "u1": 25}
    bal = balance.balance(examples, tc, target_per_class=10, buckets=[10, 20], seed=0)
    assert bal == []
