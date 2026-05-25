"""Length-stratified balancing.

Removes the prompt-length confound by enforcing equal counts per
token-length bucket across classes.
"""
import random
from collections import defaultdict
from typing import Dict, List

from kbd.data.schema import Example


def compute_token_counts(examples: List[Example], tokenizer) -> Dict[str, int]:
    """Map each example id to its token count under the given tokenizer."""
    return {
        e.id: len(tokenizer.encode(e.question, add_special_tokens=False))
        for e in examples
    }


def _bucket_index(n: int, buckets: List[int]) -> int:
    """Return the index of the bucket that token count n falls into.

    `buckets` is a list of upper bounds. The final implicit bucket holds anything
    above the last upper bound.
    """
    for i, ub in enumerate(buckets):
        if n <= ub:
            return i
    return len(buckets)


def balance(
    examples: List[Example],
    token_counts: Dict[str, int],
    target_per_class: int,
    buckets: List[int],
    seed: int = 0,
) -> List[Example]:
    """Return a length-balanced subset.

    For each token-length bucket, equal counts are drawn from each class.
    Bucket-level take counts are scaled so the per-class total approaches
    `target_per_class` while preserving the bucket distribution.
    """
    rng = random.Random(seed)
    n_buckets = len(buckets) + 1

    by_bl: Dict[tuple, List[Example]] = defaultdict(list)
    for e in examples:
        b = _bucket_index(token_counts[e.id], buckets)
        by_bl[(b, e.label)].append(e)

    labels = sorted({e.label for e in examples})

    # The most we can take from each bucket while keeping classes equal is
    # the minimum class count in that bucket.
    bucket_max = []
    for b in range(n_buckets):
        counts = [len(by_bl.get((b, l), [])) for l in labels]
        bucket_max.append(min(counts) if all(c > 0 for c in counts) else 0)

    total_balanced = sum(bucket_max)
    if total_balanced == 0:
        return []

    if total_balanced <= target_per_class:
        bucket_take = bucket_max[:]
    else:
        scale = target_per_class / total_balanced
        bucket_take = [int(round(m * scale)) for m in bucket_max]
        # Adjust rounding error so the per-class total equals target_per_class.
        diff = target_per_class - sum(bucket_take)
        order = sorted(range(n_buckets), key=lambda i: bucket_max[i], reverse=True)
        i = 0
        while diff != 0 and i < len(order) * 4:
            j = order[i % len(order)]
            if diff > 0 and bucket_take[j] < bucket_max[j]:
                bucket_take[j] += 1
                diff -= 1
            elif diff < 0 and bucket_take[j] > 0:
                bucket_take[j] -= 1
                diff += 1
            i += 1

    out: List[Example] = []
    for b in range(n_buckets):
        if bucket_take[b] == 0:
            continue
        for l in labels:
            pool = by_bl[(b, l)]
            sampled = rng.sample(pool, bucket_take[b])
            out.extend(sampled)
    return out


def length_summary(
    examples: List[Example], token_counts: Dict[str, int]
) -> Dict[str, Dict[str, float]]:
    """Per-label token-length summary statistics."""
    import statistics
    by_label: Dict[str, List[int]] = defaultdict(list)
    for e in examples:
        by_label[e.label].append(token_counts[e.id])
    out = {}
    for label, vals in by_label.items():
        sv = sorted(vals)
        n = len(sv)
        out[label] = {
            "n": n,
            "mean": statistics.mean(sv),
            "median": statistics.median(sv),
            "p10": sv[max(0, n // 10)],
            "p90": sv[min(n - 1, 9 * n // 10)],
            "min": sv[0],
            "max": sv[-1],
        }
    return out
