import json
import os
from collections import deque
import numpy as np


class SelfRealizationModule:
    """
    Meta-cognitive self-reflection engine:
    - Tracks prediction surprises (expected vs actual outcomes).
    - Diagnoses blind spots across game phases (early, mid, late) and overconfidence locks.
    - Adjusts exploration (adaptive_c_puct) and simulation multiplier.
    - Persists its rolling 100-episode memory across restarts in self_realization_report.json.
    """

    def __init__(self, report_path: str = "self_realization_report.json", window: int = 100):
        self.report_path = report_path
        self.window = window
        self.adaptive_sim_multiplier = 1.0
        self.adaptive_c_puct = 1.0
        self.diagnosed_blind_spots = []

        self.surprise_history = deque(maxlen=window)
        self.overconfidence_errors = deque(maxlen=window)
        self.outcome_history = deque(maxlen=window)
        self.phase_losses = {
            "early": deque(maxlen=window),
            "mid": deque(maxlen=window),
            "late": deque(maxlen=window),
        }

        if os.path.exists(self.report_path):
            self._load_state()

    def recommended_simulations(self, base_simulations: int = 60) -> int:
        sims = int(round(base_simulations * self.adaptive_sim_multiplier))
        return max(16, min(base_simulations * 2, sims))

    def observe_episode(self, episode_records: list[dict], final_outcome: float, base_simulations: int = 60) -> dict:
        self.outcome_history.append(float(final_outcome))

        if not episode_records:
            rep = self.summary(base_simulations)
            self.save_report(base_simulations)
            return rep

        turn_errors = []
        overconf_flags = []
        total_turns = len(episode_records)

        for idx, rec in enumerate(episode_records):
            pred = float(np.clip(rec.get("predicted_value", 0.0), -1.0, 1.0))
            actual = float(np.clip(rec.get("actual_value", final_outcome), -1.0, 1.0))
            err = abs(actual - pred)
            turn_errors.append(err)
            self.surprise_history.append(err)

            # Classify game stage (early / mid / late)
            ratio = idx / max(1, total_turns)
            if ratio < 0.33:
                self.phase_losses["early"].append(err)
            elif ratio < 0.67:
                self.phase_losses["mid"].append(err)
            else:
                self.phase_losses["late"].append(err)

            # Detect low-entropy overconfidence paired with high error
            pi = np.asarray(rec.get("policy_target", []), dtype=np.float64)
            if pi.size > 0 and pi.sum() > 0:
                p_norm = pi / pi.sum()
                nz = p_norm[p_norm > 0]
                entropy = float(-np.sum(nz * np.log(nz + 1e-12)))
                if entropy < 0.5 and err > 0.6:
                    overconf_flags.append(1.0)
                else:
                    overconf_flags.append(0.0)

        ep_surprise = float(np.mean(turn_errors)) if turn_errors else 0.0
        overconf_rate = float(np.mean(overconf_flags)) if overconf_flags else 0.0
        self.overconfidence_errors.append(overconf_rate)

        # Diagnose blind spots across phases and confidence calibration
        blind_spots = []
        for phase in ("early", "mid", "late"):
            if self.phase_losses[phase]:
                p_err = float(np.mean(self.phase_losses[phase]))
                if p_err > 0.65:
                    blind_spots.append(f"High prediction error in {phase} stage ({p_err:.2f})")

        if self.overconfidence_errors and float(np.mean(self.overconfidence_errors)) > 0.25:
            blind_spots.append("Overconfident low-entropy choices with high error")

        self.diagnosed_blind_spots = blind_spots

        # Adapt search simulations & exploration based on surprise error
        if ep_surprise > 0.65:
            self.adaptive_sim_multiplier = min(2.0, round(self.adaptive_sim_multiplier + 0.10, 2))
            self.adaptive_c_puct = min(2.5, round(self.adaptive_c_puct + 0.05, 2))
        elif ep_surprise < 0.35:
            self.adaptive_sim_multiplier = max(0.75, round(self.adaptive_sim_multiplier - 0.05, 2))
            self.adaptive_c_puct = max(0.8, round(self.adaptive_c_puct - 0.03, 2))

        rep = self.summary(base_simulations)
        self.save_report(base_simulations)
        return rep

    def summary(self, base_simulations: int = 60) -> dict:
        recent_surprise = float(np.mean(self.surprise_history)) if self.surprise_history else 0.5
        awareness = float(np.clip(1.0 - recent_surprise, 0.0, 1.0))
        return {
            "self_awareness_score": round(awareness, 3),
            "recent_surprise_error": round(recent_surprise, 4),
            "recommended_simulations": self.recommended_simulations(base_simulations),
            "adaptive_c_puct": round(self.adaptive_c_puct, 3),
            "diagnosed_blind_spots": list(self.diagnosed_blind_spots),
            "remembered_episodes": len(self.outcome_history),
        }

    def save_report(self, base_simulations: int = 60):
        rep = self.summary(base_simulations)
        rep["base_simulations"] = base_simulations
        rep["surprise_history"] = list(self.surprise_history)[-self.window:]
        rep["overconfidence_errors"] = list(self.overconfidence_errors)[-self.window:]
        rep["outcome_history"] = list(self.outcome_history)[-self.window:]
        rep["phase_losses"] = {k: list(v)[-self.window:] for k, v in self.phase_losses.items()}
        with open(self.report_path, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2)

    def _load_state(self):
        try:
            with open(self.report_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            base_ref = float(data.get("base_simulations", 60)) or 60.0
            rec_sims = float(data.get("recommended_simulations", base_ref))
            self.adaptive_sim_multiplier = max(0.5, min(2.0, rec_sims / base_ref))
            self.adaptive_c_puct = float(data.get("adaptive_c_puct", 1.0))
            self.diagnosed_blind_spots = list(data.get("diagnosed_blind_spots", []))

            self.surprise_history.clear()
            self.surprise_history.extend(data.get("surprise_history", [])[-self.window:])

            self.overconfidence_errors.clear()
            self.overconfidence_errors.extend(data.get("overconfidence_errors", [])[-self.window:])

            self.outcome_history.clear()
            self.outcome_history.extend(data.get("outcome_history", [])[-self.window:])

            loaded_phases = data.get("phase_losses", {})
            for phase in ("early", "mid", "late"):
                self.phase_losses[phase].clear()
                if isinstance(loaded_phases.get(phase), list):
                    self.phase_losses[phase].extend(loaded_phases[phase][-self.window:])
        except Exception:
            pass
