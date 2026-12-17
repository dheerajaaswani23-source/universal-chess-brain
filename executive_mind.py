import json
import os
from collections import deque


class CausalComparativeMemory:
    """
    Stores:
      1) Causal mistake chains: what sequence of moves + emotional state preceded a bad outcome.
      2) Opponent winning patterns: moves/sequences that succeeded against us and the gaps they exploited.
    """

    def __init__(self, path: str = "causal_strategy_memory.json"):
        self.path = path
        self.causal_mistakes: list[dict] = []
        self.opponent_win_patterns: dict[str, dict] = {}
        self.our_win_patterns: dict[str, dict] = {}
        self.load()

    @staticmethod
    def board_key(fen: str) -> str:
        parts = fen.split(" ")
        return " ".join(parts[:2]) if len(parts) >= 2 else fen

    def load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.causal_mistakes = data.get("causal_mistakes", [])[-250:]
                self.opponent_win_patterns = data.get("opponent_win_patterns", {})
                self.our_win_patterns = data.get("our_win_patterns", {})
            except Exception:
                pass

    def save(self):
        # Bound dictionary sizes for fast Kaggle persistence
        if len(self.opponent_win_patterns) > 4000:
            for k in list(self.opponent_win_patterns.keys())[:800]:
                del self.opponent_win_patterns[k]
        if len(self.our_win_patterns) > 4000:
            for k in list(self.our_win_patterns.keys())[:800]:
                del self.our_win_patterns[k]

        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "causal_mistakes": self.causal_mistakes[-250:],
                    "opponent_win_patterns": self.opponent_win_patterns,
                    "our_win_patterns": self.our_win_patterns,
                },
                f,
            )

    def record_episode(
        self,
        episode_id: int,
        final_outcome: float,
        my_trace: list[dict],
        opp_trace: list[dict],
    ):
        """
        my_trace items: {"fen_key": str, "move": str, "cold_val": float, "hot_mood": str}
        opp_trace items: {"fen_key": str, "move": str, "cold_val_after": float}
        """
        if final_outcome < 0:
            # Find steepest negative drops in cold evaluation as causal turning points
            drops = []
            for i in range(len(my_trace) - 1):
                delta = my_trace[i + 1]["cold_val"] - my_trace[i]["cold_val"]
                drops.append((delta, i))
            drops.sort(key=lambda x: x[0])
            turning_indices = [idx for _, idx in drops[:2]] or ([len(my_trace) - 1] if my_trace else [])

            for idx in turning_indices:
                if 0 <= idx < len(my_trace):
                    window = my_trace[max(0, idx - 2) : min(len(my_trace), idx + 2)]
                    self.causal_mistakes.append(
                        {
                            "episode_id": episode_id,
                            "trigger_move": my_trace[idx]["move"],
                            "trigger_fen_key": my_trace[idx]["fen_key"],
                            "hot_mood_at_mistake": my_trace[idx].get("hot_mood", "neutral"),
                            "cold_delta": round(
                                my_trace[min(len(my_trace) - 1, idx + 1)]["cold_val"] - my_trace[idx]["cold_val"],
                                4,
                            ),
                            "chain": [f"{w['move']}@{w['fen_key']}" for w in window],
                        }
                    )

            # Record what the winning opponent did and how much cold advantage they gained
            for item in opp_trace:
                k = item["fen_key"]
                mv = item["move"]
                entry = self.opponent_win_patterns.setdefault(k, {"moves": {}, "max_impact": 0.0})
                entry["moves"][mv] = entry["moves"].get(mv, 0) + 1
                entry["max_impact"] = round(max(entry["max_impact"], abs(item.get("cold_val_after", 0.0))), 4)

        elif final_outcome > 0:
            for item in my_trace:
                k = item["fen_key"]
                mv = item["move"]
                entry = self.our_win_patterns.setdefault(k, {"moves": {}, "count": 0})
                entry["moves"][mv] = entry["moves"].get(mv, 0) + 1
                entry["count"] += 1

        self.save()

    def comparative_advice(self, fen_key: str) -> dict:
        """
        Compares our past mistake moves vs. opponent/our winning moves for `fen_key`
        to form a coherent strategic hypothesis without altering cold evaluation.
        """
        mistake_moves = {}
        for cm in self.causal_mistakes:
            if cm.get("trigger_fen_key") == fen_key:
                tm = cm.get("trigger_move")
                if tm:
                    mistake_moves[tm] = mistake_moves.get(tm, 0) + 1

        opp_moves = self.opponent_win_patterns.get(fen_key, {}).get("moves", {})
        our_moves = self.our_win_patterns.get(fen_key, {}).get("moves", {})

        preferred = sorted(
            set(list(our_moves.keys()) + list(opp_moves.keys())),
            key=lambda m: our_moves.get(m, 0) * 1.2 + opp_moves.get(m, 0) - mistake_moves.get(m, 0) * 1.5,
            reverse=True,
        )

        hypothesis = "Hold cold accuracy and build active pressure."
        if mistake_moves and preferred:
            hypothesis = (
                f"Avoid past mistake {list(mistake_moves.keys())[0]}; "
                f"test winning pattern {preferred[0]} if cold evaluation supports it."
            )
        elif opp_moves:
            top_opp = max(opp_moves.items(), key=lambda kv: kv[1])[0]
            hypothesis = f"Opponent previously won/gained here via {top_opp}; contest that line coherently."
        elif our_moves:
            top_our = max(our_moves.items(), key=lambda kv: kv[1])[0]
            hypothesis = f"Matches prior winning pattern {top_our}; verify 5-step consequences."

        return {
            "avoid_moves": mistake_moves,
            "replicate_moves": {**opp_moves, **our_moves},
            "hypothesis": hypothesis,
        }


class HotColdExecutiveReferee:
    """
    Coordinates Hot (goals/fear/drive) and Cold (objective evaluation/search) systems,
    using Self-Realization to referee when emotion is helping vs. distorting decisions.
    """

    def __init__(self, memory_path: str = "causal_strategy_memory.json"):
        self.memory = CausalComparativeMemory(path=memory_path)
        self.recent_cold_errors: deque[float] = deque(maxlen=30)

    def referee_turn(
        self,
        ambition_summary: dict,
        fear_summary: dict,
        drive_summary: dict,
        realization_summary: dict,
        fen_key: str,
    ) -> dict:
        frustration = float(fear_summary.get("frustration", 0.0))
        ambition_gap = float(ambition_summary.get("ambition_gap", 0.5))
        awareness = float(realization_summary.get("self_awareness_score", 0.5))
        drive_mult = float(drive_summary.get("drive_multiplier", 1.0))

        # Referee rule: high emotion + low self-awareness => dampen emotional distortion on search/choice
        emotional_load = min(1.0, 0.5 * frustration + 0.35 * ambition_gap + 0.25 * max(0.0, drive_mult - 1.0))
        if emotional_load > 0.65 and awareness < 0.30:
            referee_mode = "COOL_THE_HOT_SYSTEM"
            priority_bias_weight = 0.15  # keep hot push light while accuracy is low
            exploration_bonus = 0.05
        elif ambition_gap > 0.55 and awareness >= 0.35:
            referee_mode = "CHANNEL_AMBITION_INTO_PLANS"
            priority_bias_weight = 0.35
            exploration_bonus = 0.12
        else:
            referee_mode = "BALANCED_DUAL_PROCESS"
            priority_bias_weight = 0.25
            exploration_bonus = 0.08

        comp = self.memory.comparative_advice(fen_key)

        return {
            "referee_mode": referee_mode,
            "emotional_load": round(emotional_load, 3),
            "priority_bias_weight": priority_bias_weight,
            "exploration_bonus": exploration_bonus,
            "hypothesis": comp["hypothesis"],
            "avoid_moves": comp["avoid_moves"],
            "replicate_moves": comp["replicate_moves"],
        }
