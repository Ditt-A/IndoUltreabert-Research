"""Monitor |alpha_k| and branch-to-stream update ratios; trigger 2-stage warmup if bypassed."""

from typing import Dict, List


class GateMonitor:
    def __init__(self, threshold: float = 0.01):
        self.threshold = threshold
        self.history: List[Dict[str, List[float]]] = []

    def log(self, stats: Dict[str, List[float]]) -> None:
        self.history.append(stats)

    def should_trigger_two_stage_warmup(self, window: int = 10) -> bool:
        if len(self.history) < window:
            return False
        recent = self.history[-window:]
        ratios = [r for h in recent for r in h.get("update_ratios", [])]
        if not ratios:
            return False
        return (sum(ratios) / len(ratios)) < self.threshold
