import json
import os
from collections import deque
import chess


class GapAndPatternAnalyzer:
    """
    Detects strategic gaps on the board and extracts patterns from
    both our wins/losses and the opponent's wins/losses/gaps.
    """

    @staticmethod
    def detect_board_gaps(board: chess.Board, my_color: chess.Color) -> dict:
        enemy = not my_color
        gaps = []

        # 1. Check enemy king safety / exposed squares
        ek_sq = board.king(enemy)
        if ek_sq is not None:
            ring = list(chess.SquareSet(chess.BB_KING_ATTACKS[ek_sq]))
            undefended_ring = [
                chess.square_name(sq)
                for sq in ring
                if not board.is_attacked_by(enemy, sq) and board.is_attacked_by(my_color, sq)
            ]
            if undefended_ring:
                gaps.append(f"enemy_king_soft_squares:{','.join(undefended_ring[:3])}")

        # 2. Check undefended or over-attacked enemy pieces
        for sq, piece in board.piece_map().items():
            if piece.color == enemy and piece.piece_type != chess.KING:
                att = len(board.attackers(my_color, sq))
                defn = len(board.attackers(enemy, sq))
                if att > defn:
                    gaps.append(f"target_gap:{chess.square_name(sq)}")

        # 3. Check if our own pieces are hanging (strategic vulnerability)
        my_vulnerabilities = []
        for sq, piece in board.piece_map().items():
            if piece.color == my_color and piece.piece_type != chess.KING:
                att = len(board.attackers(enemy, sq))
                defn = len(board.attackers(my_color, sq))
                if att > defn:
                    my_vulnerabilities.append(chess.square_name(sq))

        return {
            "gaps": gaps[:5],
            "my_vulnerabilities": my_vulnerabilities[:5],
            "has_attack_gap": len(gaps) > 0,
            "has_vulnerability": len(my_vulnerabilities) > 0,
        }


class CausalComparativeMemory:
    """
    Stores:
      1) Causal mistake chains: decision sequence + emotional state + cold drop leading to trouble/loss.
      2) Opponent & self patterns across wins, losses, and exposed gaps.
    """

    def __init__(self, path: str = "causal_strategy_memory.json"):
        self.path = path
        self.causal_mistakes: list[dict] = []
        self.opponent_win_patterns: dict[str, dict] = {}
        self.opponent_loss_gaps: dict[str, dict] = {}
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
                self.causal_mistakes = data.get("causal_mistakes", [])[-300:]
                self.opponent_win_patterns = data.get("opponent_win_patterns", {})
                self.opponent_loss_gaps = data.get("opponent_loss_gaps", {})
                self.our_win_patterns = data.get("our_win_patterns", {})
            except Exception:
                pass

    def save(self):
        for store in (self.opponent_win_patterns, self.opponent_loss_gaps, self.our_win_patterns):
            if len(store) > 4000:
                for k in list(store.keys())[:800]:
                    del store[k]

        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "causal_mistakes": self.causal_mistakes[-300:],
                    "opponent_win_patterns": self.opponent_win_patterns,
                    "opponent_loss_gaps": self.opponent_loss_gaps,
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
        my_trace items: {"fen_key": str, "move": str, "cold_val": float, "hot_mood": str, "gaps": list[str]}
        opp_trace items: {"fen_key": str, "move": str, "cold_val_after": float, "gaps": list[str]}
        """
        if final_outcome < 0:
            # Causal own-mistake memory: pinpoint steepest cold drops and retain emotional context
            drops = []
            for i in range(len(my_trace) - 1):
                delta = my_trace[i + 1]["cold_val"] - my_trace[i]["cold_val"]
                drops.append((delta, i))
            drops.sort(key=lambda x: x[0])
            turning_indices = [idx for _, idx in drops[:2]] or ([len(my_trace) - 1] if my_trace else [])

            for idx in turning_indices:
                if 0 <= idx < len(my_trace):
                    window = my_trace[max(0, idx - 2) : min(len(my_trace), idx + 2)]
                    cold_delta = round(
                        my_trace[min(len(my_trace) - 1, idx + 1)]["cold_val"] - my_trace[idx]["cold_val"],
                        4,
                    )
                    salience = round(min(1.0, 0.4 + abs(cold_delta)), 3)
                    self.causal_mistakes.append(
                        {
                            "episode_id": episode_id,
                            "trigger_move": my_trace[idx]["move"],
                            "trigger_fen_key": my_trace[idx]["fen_key"],
                            "hot_mood_at_mistake": my_trace[idx].get("hot_mood", "neutral"),
                            "cold_delta": cold_delta,
                            "memory_salience": salience,
                            "chain": [f"{w['move']}@{w['fen_key']}" for w in window],
                        }
                    )

            # Opponent winning pattern memory: what the winning opponent played & what gaps they exploited
            for item in opp_trace:
                k = item["fen_key"]
                mv = item["move"]
                entry = self.opponent_win_patterns.setdefault(
                    k, {"moves": {}, "max_impact": 0.0, "exploited_gaps": []}
                )
                entry["moves"][mv] = entry["moves"].get(mv, 0) + 1
                entry["max_impact"] = round(max(entry["max_impact"], abs(item.get("cold_val_after", 0.0))), 4)
                for g in item.get("gaps", []):
                    if g not in entry["exploited_gaps"]:
                        entry["exploited_gaps"].append(g)

        elif final_outcome > 0:
            # When we win, record our winning moves AND note gaps the opponent left behind
            for item in my_trace:
                k = item["fen_key"]
                mv = item["move"]
                entry = self.our_win_patterns.setdefault(k, {"moves": {}, "count": 0})
                entry["moves"][mv] = entry["moves"].get(mv, 0) + 1
                entry["count"] += 1

            for o_item in opp_trace[-6:]:
                ok = o_item["fen_key"]
                omv = o_item["move"]
                loss_gap = self.opponent_loss_gaps.setdefault(ok, {"losing_moves": {}, "count": 0})
                loss_gap["losing_moves"][omv] = loss_gap["losing_moves"].get(omv, 0) + 1
                loss_gap["count"] += 1

        self.save()

    def comparative_analysis(self, fen_key: str, board_gaps: dict) -> dict:
        mistake_moves = {}
        mistake_salience = {}
        for cm in self.causal_mistakes:
            if cm.get("trigger_fen_key") == fen_key:
                tm = cm.get("trigger_move")
                if tm:
                    mistake_moves[tm] = mistake_moves.get(tm, 0) + 1
                    mistake_salience[tm] = max(mistake_salience.get(tm, 0.0), float(cm.get("memory_salience", 0.5)))

        opp_win = self.opponent_win_patterns.get(fen_key, {}).get("moves", {})
        our_win = self.our_win_patterns.get(fen_key, {}).get("moves", {})
        opp_loss = self.opponent_loss_gaps.get(fen_key, {}).get("losing_moves", {})

        candidates = sorted(
            set(list(our_win.keys()) + list(opp_win.keys()) + list(mistake_moves.keys())),
            key=lambda m: (
                our_win.get(m, 0) * 1.25
                + opp_win.get(m, 0) * 1.1
                + (0.3 if m not in opp_loss else 0.0)
                - mistake_moves.get(m, 0) * 1.6
            ),
            reverse=True,
        )

        gaps = board_gaps.get("gaps", [])
        if mistake_moves and candidates:
            top_cand = candidates[0]
            top_bad = list(mistake_moves.keys())[0]
            hypothesis = (
                f"Hypothesis [Avoid Pain & Replicate]: skip {top_bad} (past cold drop); "
                f"test {top_cand} if cold evaluation confirms."
            )
        elif gaps:
            hypothesis = f"Hypothesis [Exploit Gap]: press {gaps[0]} while keeping cold evaluation sound."
        elif opp_win:
            top_opp = max(opp_win.items(), key=lambda kv: kv[1])[0]
            hypothesis = f"Hypothesis [Replicate Winning Pattern]: test opponent winning move {top_opp} coherently."
        elif our_win:
            top_our = max(our_win.items(), key=lambda kv: kv[1])[0]
            hypothesis = f"Hypothesis [Repeat Proven Win]: build on prior winning move {top_our}."
        else:
            hypothesis = "Hypothesis [Build Structure & Probe]: create clean pressure without exposing vulnerabilities."

        return {
            "avoid_moves": mistake_moves,
            "mistake_salience": mistake_salience,
            "replicate_moves": {**opp_win, **our_win},
            "opponent_losing_moves": opp_loss,
            "hypothesis": hypothesis,
        }


class HotColdExecutiveReferee:
    """
    Executive controller where:
      - Hot modules (Ambition, Fear, Drive) shape attention focus, risk tolerance,
        novelty/exploration rate, and memory salience.
      - Cold calculation stays uncorrupted as the objective truth check.
      - Self-Realization referees whether hot pressure is helping or distorting decisions.
    """

    def __init__(self, memory_path: str = "causal_strategy_memory.json"):
        self.memory = CausalComparativeMemory(path=memory_path)
        self.gap_analyzer = GapAndPatternAnalyzer()
        self.recent_outcomes: deque[float] = deque(maxlen=15)

    def referee_turn(
        self,
        board: chess.Board | None,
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

        board_gaps = (
            self.gap_analyzer.detect_board_gaps(board, board.turn)
            if board is not None
            else {"gaps": [], "my_vulnerabilities": [], "has_attack_gap": False, "has_vulnerability": False}
        )
        comp = self.memory.comparative_analysis(fen_key, board_gaps)

        # Hot executive modulation (attention, risk, exploration, memory depth)
        emotional_load = min(1.0, 0.45 * frustration + 0.35 * ambition_gap + 0.20 * max(0.0, drive_mult - 1.0))

        if board_gaps["has_vulnerability"] and frustration >= 0.4:
            attention_focus = "DEFEND_VULNERABILITY_AND_COUNTER"
        elif board_gaps["has_attack_gap"] and ambition_gap >= 0.4:
            attention_focus = "EXPLOIT_OPPONENT_GAP"
        elif comp["replicate_moves"]:
            attention_focus = "COMPARE_PAST_MISTAKE_VS_WIN_PATTERN"
        else:
            attention_focus = "BUILD_INITIATIVE_AND_STRUCTURE"

        # Self-Realization referee decides how much hot priority weight is safe right now
        if emotional_load > 0.65 and awareness < 0.30:
            referee_mode = "REFEREE_COOL_HOT_OVERRIDE"
            priority_bias_weight = 0.14
            risk_tolerance = 0.25
            exploration_bonus = 0.04
            memory_salience_mult = 1.35  # remember high-stress turns deeply
        elif ambition_gap >= 0.55 and awareness >= 0.35:
            referee_mode = "REFEREE_CHANNEL_AMBITION"
            priority_bias_weight = 0.36
            risk_tolerance = 0.65
            exploration_bonus = 0.14
            memory_salience_mult = 1.15
        else:
            referee_mode = "REFEREE_BALANCED_DUAL_PROCESS"
            priority_bias_weight = 0.25
            risk_tolerance = 0.45
            exploration_bonus = 0.08
            memory_salience_mult = 1.0

        return {
            "referee_mode": referee_mode,
            "attention_focus": attention_focus,
            "emotional_load": round(emotional_load, 3),
            "priority_bias_weight": priority_bias_weight,
            "risk_tolerance": risk_tolerance,
            "exploration_bonus": exploration_bonus,
            "memory_salience_mult": memory_salience_mult,
            "hypothesis": comp["hypothesis"],
            "board_gaps": board_gaps["gaps"],
            "my_vulnerabilities": board_gaps["my_vulnerabilities"],
            "avoid_moves": comp["avoid_moves"],
            "mistake_salience": comp["mistake_salience"],
            "replicate_moves": comp["replicate_moves"],
            "opponent_losing_moves": comp["opponent_losing_moves"],
        }
