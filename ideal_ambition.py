import json
import os
from collections import deque
import numpy as np


class IdealAmbitionModule:
    """
    Defines the brain's North Star: an ideal win-rate standard (default 1.0 = winning every game).
    Measures the 'ambition gap' between current performance and perfection, translating that gap
    into awareness urgency and drive pressure.
    """

    def __init__(
        self,
        state_path: str = "ideal_ambition_state.json",
        target_win_rate: float = 1.0,
        window: int = 100,
    ):
        self.state_path = state_path
        self.target_win_rate = float(np.clip(target_win_rate, 0.1, 1.0))
        self.outcomes = deque(maxlen=window)
        self.total_episodes = 0
        self.total_wins = 0
        self.current_win_rate = 0.0
        self.ambition_gap = self.target_win_rate
        self.peak_win_rate = 0.0
        if os.path.exists(self.state_path):
            self._load()

    def record_episode(self, final_outcome: float) -> dict:
        self.total_episodes += 1
        won = 1.0 if float(final_outcome) > 0.0 else 0.0
        if won > 0.0:
            self.total_wins += 1
        self.outcomes.append(won)

        self.current_win_rate = float(np.mean(self.outcomes)) if self.outcomes else 0.0
        if self.current_win_rate > self.peak_win_rate:
            self.peak_win_rate = self.current_win_rate

        # Distance from the ideal 100% win standard (0.0 = perfection, 1.0 = maximum distance)
        self.ambition_gap = float(np.clip(self.target_win_rate - self.current_win_rate, 0.0, 1.0))

        rep = self.summary()
        with open(self.state_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)
        return rep

    def drive_boost(self) -> float:
        """Returns a multiplier boost (1.00 to 1.40) proportional to how far the brain is from its ideal."""
        return round(1.0 + 0.40 * self.ambition_gap, 3)

    def awareness_pressure(self) -> float:
        """Returns an urgency signal (0.0 to 1.0) pushing Self-Realization to scrutinize errors."""
        return round(float(np.clip(self.ambition_gap ** 0.85, 0.0, 1.0)), 3)

    def summary(self) -> dict:
        return {
            "target_win_rate": round(self.target_win_rate, 3),
            "current_win_rate": round(self.current_win_rate, 3),
            "peak_win_rate": round(self.peak_win_rate, 3),
            "ambition_gap": round(self.ambition_gap, 3),
            "total_episodes": self.total_episodes,
            "total_wins": self.total_wins,
            "ambition_drive_boost": self.drive_boost(),
            "awareness_pressure": self.awareness_pressure(),
        }

    def _load(self):
        try:
            with open(self.state_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.target_win_rate = float(data.get("target_win_rate", self.target_win_rate))
            self.current_win_rate = float(data.get("current_win_rate", self.current_win_rate))
            self.peak_win_rate = float(data.get("peak_win_rate", self.peak_win_rate))
            self.ambition_gap = float(data.get("ambition_gap", self.ambition_gap))
            self.total_episodes = int(data.get("total_episodes", self.total_episodes))
            self.total_wins = int(data.get("total_wins", self.total_wins))
        except Exception:
            pass
