import json
from collections import deque
from datetime import datetime, timezone
import numpy as np


class SelfObservatoryModule:
    def __init__(self, trace_path: str = "observatory_trace.jsonl", snapshot_path: str = "observatory_snapshot.json", buffer_size: int = 200):
        self.trace_path = trace_path
        self.snapshot_path = snapshot_path
        self.recent_turns = deque(maxlen=buffer_size)
        self.anomalies = deque(maxlen=50)
        self.last_value_by_side = {}
        self.total_observations = 0

    def reset_episode(self):
        self.last_value_by_side = {}

    def record_turn(self, episode_id: int, turn_idx: int, chosen_action: int, prior_probs: np.ndarray, mcts_policy: np.ndarray, value_estimate: float, simulations_used: int, realization_state: dict | None = None, drive_state: dict | None = None, action_label: str | None = None) -> dict:
        self.total_observations += 1
        prior_arr = np.asarray(prior_probs, dtype=np.float32)
        post_arr = np.asarray(mcts_policy, dtype=np.float32)
        policy_shift = float(0.5 * np.sum(np.abs(post_arr - prior_arr)))

        side = turn_idx % 2
        prev_side_val = self.last_value_by_side.get(side)
        value_delta = 0.0 if prev_side_val is None else float(value_estimate - prev_side_val)

        top_idx = np.argsort(post_arr)[::-1][:3]
        top_candidates = [
            {"action": int(i), "prior": round(float(prior_arr[i]), 4), "mcts_share": round(float(post_arr[i]), 4)}
            for i in top_idx if post_arr[i] > 0.0
        ]

        flags = []
        if abs(value_delta) > 0.45:
            flags.append("true_position_swing")
        if top_candidates and top_candidates[0]["mcts_share"] > 0.92 and policy_shift < 0.05:
            flags.append("unquestioned_lock")
        if flags:
            self.anomalies.append({"episode": episode_id, "turn": turn_idx, "flags": flags, "value_delta": round(value_delta, 4)})

        entry = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "episode": episode_id,
            "turn": turn_idx,
            "chosen_action": int(chosen_action),
            "action_label": action_label,
            "value": round(float(value_estimate), 4),
            "value_delta": round(value_delta, 4),
            "policy_shift": round(policy_shift, 4),
            "simulations": int(simulations_used),
            "top_candidates": top_candidates,
            "flags": flags,
        }
        self.last_value_by_side[side] = float(value_estimate)
        self.recent_turns.append(entry)

        with open(self.trace_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")

        snap = self.get_snapshot(realization_state, drive_state)
        with open(self.snapshot_path, "w", encoding="utf-8") as f:
            json.dump(snap, f, indent=2)
        return entry

    def get_snapshot(self, realization_state: dict | None = None, drive_state: dict | None = None) -> dict:
        recent = list(self.recent_turns)
        return {
            "total_observed_turns": self.total_observations,
            "recent_avg_policy_shift": round(float(np.mean([t["policy_shift"] for t in recent[-50:]])), 4) if recent else 0.0,
            "recent_avg_simulations": round(float(np.mean([t["simulations"] for t in recent[-50:]])), 1) if recent else 0.0,
            "recent_anomalies": list(self.anomalies)[-10:],
            "last_turn": recent[-1] if recent else None,
            "self_realization": realization_state,
            "success_drive": drive_state,
        }
