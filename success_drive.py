import json
import os
from collections import deque
import numpy as np


class SuccessDriveModule:
    def __init__(self, state_path: str = "success_drive_state.json", ambition: float = 0.45, draw_aversion: float = 0.35, window: int = 100):
        self.state_path = state_path
        self.ambition = float(np.clip(ambition, 0.0, 1.0))
        self.draw_aversion = float(np.clip(draw_aversion, 0.0, 1.0))
        self.drive_multiplier = 1.0
        self.recent_outcomes = deque(maxlen=window)
        self.best_outcome_seen = -float("inf")
        if os.path.exists(self.state_path):
            self._load()

    def shape_value(self, raw_value: float) -> float:
        v = float(np.clip(raw_value, -1.0, 1.0))
        shaped = v
        # Boost decisive positive paths non-linearly
        if v > 0.0:
            shaped += self.ambition * self.drive_multiplier * (v ** 2) * 0.30
        # Always penalize flat draw/stagnation territory so the brain pushes for a result
        if abs(v) < 0.15:
            shaped -= self.draw_aversion * self.drive_multiplier * 0.25
        return float(np.clip(shaped, -1.0, 1.0))

    def shape_policy_scores(self, policy_probs: np.ndarray, valid_actions: list[int]) -> np.ndarray:
        probs = np.asarray(policy_probs, dtype=np.float32).copy()
        if not valid_actions:
            return probs
        power = 1.0 + 0.40 * self.ambition * self.drive_multiplier
        mask = np.zeros_like(probs)
        mask[valid_actions] = 1.0
        adjusted = np.power(np.maximum(probs, 1e-8), power) * mask
        total = float(adjusted.sum())
        if total > 0:
            adjusted /= total
        else:
            adjusted[valid_actions] = 1.0 / len(valid_actions)
        return adjusted

    def compute_turn_simulations(self, base_simulations: int, current_value: float, previous_value: float | None = None) -> int:
        sims = float(base_simulations) * self.drive_multiplier
        if previous_value is not None:
            swing = abs(current_value - previous_value)
            if swing > 0.25:
                sims *= 1.0 + min(0.6, swing)
        if abs(current_value) < 0.25:
            sims *= 1.20
        return max(16, int(round(sims)))

    def record_outcome(self, outcome: float, base_simulations: int = 80) -> dict:
        val = float(outcome)
        self.recent_outcomes.append(val)
        if val > self.best_outcome_seen:
            self.best_outcome_seen = val
        avg_recent = float(np.mean(self.recent_outcomes))
        # Raise drive whenever outcomes are losing OR stuck in draws (<= 0.1)
        if avg_recent <= 0.10:
            self.drive_multiplier = min(1.75, round(self.drive_multiplier + 0.05, 2))
        elif avg_recent > 0.45:
            self.drive_multiplier = max(0.95, round(self.drive_multiplier - 0.02, 2))
        rep = self.summary(base_simulations)
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        return rep

    def summary(self, base_simulations: int = 80) -> dict:
        avg_recent = float(np.mean(self.recent_outcomes)) if self.recent_outcomes else 0.0
        return {
            "ambition": self.ambition,
            "draw_aversion": self.draw_aversion,
            "drive_multiplier": self.drive_multiplier,
            "recent_avg_outcome": round(avg_recent, 3),
            "pushed_simulations": self.compute_turn_simulations(base_simulations, avg_recent),
        }

    def _load(self):
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.ambition = float(data.get("ambition", self.ambition))
            self.draw_aversion = float(data.get("draw_aversion", self.draw_aversion))
            self.drive_multiplier = float(data.get("drive_multiplier", self.drive_multiplier))
            if data.get("best_outcome_seen") is not None:
                self.best_outcome_seen = float(data["best_outcome_seen"])
        except Exception:
            pass
