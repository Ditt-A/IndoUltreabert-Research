"""Streaming 2.0B-token Indonesian CPT corpus recipe & leakage audit scaffold."""

from typing import Dict, Iterable, List, Set


def compute_source_quotas(corpus_cfg: Dict) -> Dict[str, int]:
    total = int(corpus_cfg["total_target_tokens"])
    quotas = {}
    for src in corpus_cfg["sources"]:
        quotas[src["name"]] = int(src["target_tokens"])
    if sum(quotas.values()) != total:
        raise ValueError(f"Source quotas sum to {sum(quotas.values())}, expected {total}")
    return quotas


def exact_leakage_filter(texts: Iterable[str], forbidden_hashes: Set[str]) -> Iterable[str]:
    """Yield only documents not matching any exact normalized hash from eval/test splits."""
    import hashlib
    for t in texts:
        key = hashlib.sha256(" ".join(t.lower().split()).encode("utf-8")).hexdigest()
        if key not in forbidden_hashes:
            yield t
