import json
import os
from collections import deque
import numpy as np


class SelfRealizationModule:
    def __init__(self, report_path: str = "self_realization_report.json", window: int = 100):
        self.report_path = report_path
        self.surprise_history = deque(maxlen=window)
        self.overconfidence_errors = deque(maxlen=window)
        self.outcome_history = deque(maxlen=window)
        self.phase_losses = {"early": [], "mid": [], "late": []}
        self.adaptive_sim_multiplier = 1.0
        self.adaptive_c_puct = 1.5
        self.blind_spots = []
        if os.path.exists(self.report_path):
            self._load()

    @staticmethod
    def _entropy(probs: np.ndarray) -> float:
        p = probs[probs > 1e-8]
        return float(-np.sum(p * np.log(p))) if len(p) else 0.0

    def observe_episode(self, records: list[dict], final_outcome: float, base_simulations: int) -> dict:
        if not records:
            return self.summary(base_simulations)

        surprises = []
        overconf = 0
        for rec in records:
            err = abs(float(rec["actual_value"]) - float(rec["predicted_value"]))
            surprises.append(err)
            if self._entropy(np.asarray(rec["policy_target"], dtype=np.float32)) < 0.4 and err > 0.6:
                overconf += 1
            ratio = rec["step_idx"] / max(rec["total_steps"], 1)
            phase = "early" if ratio < 0.33 else ("mid" if ratio < 0.67 else "late")
            self.phase_losses[phase].append(err)

        self.surprise_history.append(float(np.mean(surprises)))
        self.overconfidence_errors.append(overconf)
        self.outcome_history.append(float(final_outcome))

        recent_surprise = float(np.mean(self.surprise_history))
        recent_overconf = float(np.mean(self.overconfidence_errors))

        if recent_surprise > 0.55:
            self.adaptive_sim_multiplier = min(2.0, round(self.adaptive_sim_multiplier + 0.1, 2))
            self.adaptive_c_puct = min(2.5, round(self.adaptive_c_puct + 0.05, 2))
        elif recent_surprise < 0.25 and len(self.surprise_history) >= 10:
            self.adaptive_sim_multiplier = max(0.75, round(self.adaptive_sim_multiplier - 0.05, 2))
            self.adaptive_c_puct = max(1.0, round(self.adaptive_c_puct - 0.05, 2))

        if recent_overconf >= 2.0:
            self.adaptive_c_puct = min(2.5, round(self.adaptive_c_puct + 0.1, 2))

        spots = []
        phase_means = {k: float(np.mean(v[-50:])) for k, v in self.phase_losses.items() if v}
        if phase_means:
            worst = max(phase_means, key=phase_means.get)
            if phase_means[worst] > 0.45:
                spots.append(f"High prediction error in {worst} stage ({phase_means[worst]:.2f})")
        if recent_overconf >= 1.5:
            spots.append("Overconfident low-entropy choices with high error")
        self.blind_spots = spots

        rep = self.summary(base_simulations)
        with open(self.report_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        return rep

    def recommended_simulations(self, base_simulations: int) -> int:
        return max(16, int(round(base_simulations * self.adaptive_sim_multiplier)))

    def summary(self, base_simulations: int = 80) -> dict:
        surprise = float(np.mean(self.surprise_history)) if self.surprise_history else 0.0
        return {
            "self_awareness_score": round(max(0.0, min(1.0, 1.0 - surprise)), 3),
            "recent_surprise_error": round(surprise, 4),
            "recommended_simulations": self.recommended_simulations(base_simulations),
            "adaptive_c_puct": self.adaptive_c_puct,
            "diagnosed_blind_spots": self.blind_spots,
        }

    def _load(self):
        try:
            with open(self.report_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.adaptive_sim_multiplier = float(data.get("adaptive_sim_multiplier", 1.0))
            self.adaptive_c_puct = float(data.get("adaptive_c_puct", 1.5))
            self.blind_spots = list(data.get("diagnosed_blind_spots", []))
        except Exception:
            pass
