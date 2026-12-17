import json
import os
import chess


class StrategyMemoryLayer:
    """
    Learns strategic mindsets, remembers past mistakes/failures, and studies
    the opponent's winning moves & sequences so the brain can replicate them
    in future matches. Persists across Kaggle sessions via JSON.
    """

    def __init__(self, path: str = "strategy_memory.json"):
        self.path = path
        # Maps simplified board FEN (piece placement + turn) -> dict of {move_uci: count}
        self.winning_moves: dict[str, dict[str, int]] = {}
        self.mistake_moves: dict[str, dict[str, int]] = {}
        self.opponent_sequences: list[dict] = []  # Stores short winning move sequences
        self.stats = {
            "games_studied": 0,
            "losses_analyzed": 0,
            "wins_recorded": 0,
            "replicated_hits": 0,
        }
        self.load()

    def _board_key(self, board: chess.Board) -> str:
        # Use board layout + turn so positions match even across different games
        parts = board.fen().split(" ")
        return " ".join(parts[:2])

    def load(self):
        if os.path.exists(self.path):
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.winning_moves = data.get("winning_moves", {})
                self.mistake_moves = data.get("mistake_moves", {})
                self.opponent_sequences = data.get("opponent_sequences", [])[-300:]
                self.stats = data.get("stats", self.stats)
            except Exception:
                pass

    def save(self):
        data = {
            "winning_moves": self.winning_moves,
            "mistake_moves": self.mistake_moves,
            "opponent_sequences": self.opponent_sequences[-300:],
            "stats": self.stats,
        }
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def choose_strategic_mindset(self, board: chess.Board) -> str:
        key = self._board_key(board)
        if key in self.winning_moves:
            return "REPLICATE PROVEN WINNING LINE"
        if key in self.mistake_moves:
            return "AVOID PAST FAILURE & ADAPT"
        if board.fullmove_number <= 10:
            return "BUILD CENTER & SAFE STRUCTURE"
        if board.is_check():
            return "COUNTER-DEFEND UNDER PRESSURE"
        return "CREATE THREATS & RESTRICT OPPONENT"

    def score_move_from_memory(self, board: chess.Board, move_uci: str) -> float:
        """
        Returns a strategic adjustment in [-0.45, +0.45]:
        - Positive if this move won for us or the opponent in this exact position.
        - Negative if this move was played in past losses in this position.
        """
        key = self._board_key(board)
        bonus = 0.0

        win_counts = self.winning_moves.get(key, {})
        if move_uci in win_counts:
            bonus += min(0.45, 0.15 * win_counts[move_uci])
            self.stats["replicated_hits"] += 1

        fail_counts = self.mistake_moves.get(key, {})
        if move_uci in fail_counts:
            bonus -= min(0.40, 0.14 * fail_counts[move_uci])

        return round(bonus, 4)

    def learn_from_completed_game(
        self,
        my_history: list[tuple[str, str]],
        opp_history: list[tuple[str, str]],
        final_outcome: float,
    ) -> dict:
        """
        my_history: list of (board_fen_before_move, move_uci)
        opp_history: list of (board_fen_before_move, move_uci)
        final_outcome: +1.0 (we won), -1.0 (opponent won), 0.0 (draw)
        """
        self.stats["games_studied"] += 1
        lesson = ""

        if final_outcome > 0:
            self.stats["wins_recorded"] += 1
            for fen_key, mv_uci in my_history:
                self.winning_moves.setdefault(fen_key, {})
                self.winning_moves[fen_key][mv_uci] = self.winning_moves[fen_key].get(mv_uci, 0) + 1
            lesson = f"Stored {len(my_history)} of our winning moves to repeat in future games."

        elif final_outcome < 0:
            self.stats["losses_analyzed"] += 1
            # 1. Remember our mistakes (focus heavily on final moves leading into the loss)
            for fen_key, mv_uci in my_history[-12:]:
                self.mistake_moves.setdefault(fen_key, {})
                self.mistake_moves[fen_key][mv_uci] = self.mistake_moves[fen_key].get(mv_uci, 0) + 1

            # 2. Study & adopt the winning opponent's moves so we can replicate them!
            for fen_key, opp_mv_uci in opp_history:
                self.winning_moves.setdefault(fen_key, {})
                self.winning_moves[fen_key][opp_mv_uci] = self.winning_moves[fen_key].get(opp_mv_uci, 0) + 1

            # Save the opponent's finishing sequence (last 6 moves)
            finishing_seq = [mv for _, mv in opp_history[-6:]]
            if finishing_seq:
                self.opponent_sequences.append({
                    "type": "opponent_win_sequence",
                    "moves": finishing_seq,
                })
            lesson = (
                f"Analyzed loss: flagged {min(12, len(my_history))} failure moves to avoid and "
                f"absorbed {len(opp_history)} opponent winning moves to replicate."
            )
        else:
            lesson = "Draw recorded: balanced line kept in neural memory."

        # Keep dictionaries bounded so JSON stays fast across hundreds of games
        if len(self.winning_moves) > 6000:
            for old_key in list(self.winning_moves.keys())[:1000]:
                del self.winning_moves[old_key]
        if len(self.mistake_moves) > 4000:
            for old_key in list(self.mistake_moves.keys())[:800]:
                del self.mistake_moves[old_key]

        self.save()
        return {
            "mindset_lesson": lesson,
            "known_winning_positions": len(self.winning_moves),
            "known_failure_positions": len(self.mistake_moves),
            "saved_sequences": len(self.opponent_sequences),
            "replicated_hits": self.stats["replicated_hits"],
        }
