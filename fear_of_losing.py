import json
import os
import numpy as np


class FearOfLosingModule:
    """
    Models loss-aversion, frustration, and recovery urgency.
    - Every loss spikes frustration and widens distance from Ideal Ambition.
    - Frustration triggers heightened awareness (deeper search & wider exploration) and learning urgency.
    - Wins gradually relieve frustration while keeping a healthy baseline vigilance against losing.
    """

    def __init__(
        self,
        state_path: str = "fear_of_losing_state.json",
        base_fear: float = 0.25,
    ):
        self.state_path = state_path
        self.base_fear = float(np.clip(base_fear, 0.0, 1.0))
        self.fear_level = self.base_fear
        self.frustration = 0.0
        self.losing_streak = 0
        self.total_losses = 0
        self.total_draws = 0
        if os.path.exists(self.state_path):
            self._load()

    def shape_value(self, raw_value: float) -> float:
        """
        Makes negative evaluations sting sharper than equal positive evaluations,
        motivating the search tree to fight harder in bad positions instead of resigning passively.
        """
        v = float(np.clip(raw_value, -1.0, 1.0))
        if v < 0.0:
            sting = 1.0 + 0.35 * self.fear_level + 0.25 * self.frustration
            v = v * sting
        return float(np.clip(v, -1.0, 1.0))

    def record_outcome(self, final_outcome: float, ambition_gap: float = 1.0) -> dict:
        outcome = float(final_outcome)
        if outcome < 0.0:
            # Loss: sharp frustration spike amplified by how far we are from ideal ambition
            self.losing_streak += 1
            self.total_losses += 1
            streak_factor = min(0.25, 0.04 * self.losing_streak)
            self.frustration = float(np.clip(self.frustration + 0.14 + 0.10 * ambition_gap + streak_factor, 0.0, 1.0))
            self.fear_level = float(np.clip(self.fear_level + 0.08 + 0.05 * ambition_gap, 0.1, 1.0))
        elif outcome == 0.0:
            # Draw: mild frustration because a draw still misses the ideal win ambition
            self.losing_streak = 0
            self.total_draws += 1
            self.frustration = float(np.clip(self.frustration + 0.04 * ambition_gap, 0.0, 1.0))
            self.fear_level = float(np.clip(self.fear_level + 0.01, 0.1, 1.0))
        else:
            # Win: relieves frustration, keeps baseline vigilance intact
            self.losing_streak = 0
            self.frustration = float(np.clip(self.frustration * 0.65 - 0.05, 0.0, 1.0))
            self.fear_level = float(np.clip(self.fear_level * 0.90, self.base_fear, 1.0))

        rep = self.summary()
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        return rep

    def awareness_boost(self) -> float:
        """Frustration + fear trigger sharper self-scrutiny (0.0 to 0.50 extra sensitivity)."""
        return round(0.30 * self.frustration + 0.20 * self.fear_level, 3)

    def exploration_boost(self) -> float:
        """Pushes c_puct wider when frustrated so the brain stops repeating losing habits."""
        return round(0.45 * self.frustration, 3)

    def simulation_boost(self) -> float:
        """Scales search simulations up (1.0x to 1.45x) when fear/frustration are high."""
        return round(1.0 + 0.25 * self.frustration + 0.20 * self.fear_level, 3)

    def learning_urgency_epochs(self, base_epochs: int = 3) -> int:
        """Increases self-modification training passes when frustrated by losses."""
        extra = int(round(3 * self.frustration))
        return max(base_epochs, base_epochs + extra)

    def summary(self) -> dict:
        return {
            "fear_level": round(self.fear_level, 3),
            "frustration": round(self.frustration, 3),
            "losing_streak": self.losing_streak,
            "total_losses": self.total_losses,
            "total_draws": self.total_draws,
            "awareness_boost": self.awareness_boost(),
            "exploration_boost": self.exploration_boost(),
            "simulation_boost": self.simulation_boost(),
        }

    def _load(self):
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.fear_level = float(data.get("fear_level", self.fear_level))
            self.frustration = float(data.get("frustration", self.frustration))
            self.losing_streak = int(data.get("losing_streak", self.losing_streak))
            self.total_losses = int(data.get("total_losses", self.total_losses))
            self.total_draws = int(data.get("total_draws", self.total_draws))
        except Exception:
            pass
