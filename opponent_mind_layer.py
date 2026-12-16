import chess
from consequence_layer import ConsequenceThinkingLayer


class OpponentMindLayer:
    """
    Tracks opponent expectations vs. actual moves:
    - Records what move/plan was expected from the opponent.
    - When the opponent plays a different move, explains why the expected move
      wasn't played or wasn't chosen, identifies what moves the opponent is
      planning now, and scores how that affects our game.
    """

    def __init__(self):
        self.expected_move_uci: str | None = None
        self.expected_reason: str = ""
        self.consequence = ConsequenceThinkingLayer()

    def set_expectation(self, board_after_my_move: chess.Board):
        """
        Call right after our move is pushed on `board_after_my_move` (so it is now
        the opponent's turn) to record the move we expect the opponent to make.
        """
        legal = list(board_after_my_move.legal_moves)
        if not legal:
            self.expected_move_uci = None
            self.expected_reason = "No legal moves remaining."
            return

        best_move = max(legal, key=lambda m: self.consequence.analyze_move(board_after_my_move, m)["net_consequence"])
        info = self.consequence.analyze_move(board_after_my_move, best_move)
        self.expected_move_uci = best_move.uci()
        if info["captured_value"] > 0:
            self.expected_reason = f"Expected capture on {chess.square_name(best_move.to_square)} (value {info['captured_value']})."
        elif info["gives_check"]:
            self.expected_reason = "Expected checking move to pressure our king."
        else:
            self.expected_reason = "Expected highest-consequence developing/positional move."

    def observe_opponent_move(self, board_before_opp: chess.Board, actual_move: chess.Move, board_after_opp: chess.Board) -> dict:
        """
        Compares `actual_move` against `self.expected_move_uci` and analyzes
        the opponent's current plans and impact on our game.
        """
        actual_uci = actual_move.uci()
        expected_uci = self.expected_move_uci
        matched = (expected_uci is not None and actual_uci == expected_uci)

        # 1. Why didn't they play what we expected?
        if matched:
            why_not_expected = "Opponent followed our expected plan."
        elif not expected_uci:
            why_not_expected = "No prior expectation was set."
        else:
            exp_move = chess.Move.from_uci(expected_uci)
            if exp_move not in board_before_opp.legal_moves:
                why_not_expected = f"Expected {expected_uci} became illegal after the previous move."
            else:
                exp_info = self.consequence.analyze_move(board_before_opp, exp_move)
                act_info = self.consequence.analyze_move(board_before_opp, actual_move)
                if act_info["net_consequence"] > exp_info["net_consequence"]:
                    why_not_expected = f"Opponent found a higher-impact move ({actual_uci}) than {expected_uci}."
                elif act_info["gives_check"]:
                    why_not_expected = f"Opponent prioritized a direct check ({actual_uci}) over {expected_uci}."
                else:
                    why_not_expected = f"Opponent shifted plans to {actual_uci} instead of {expected_uci}."

        # 2. What moves are they planning now? (Top legal follow-ups from current board)
        planned_moves = []
        if not board_after_opp.is_game_over(claim_draw=True):
            opp_legal = list(board_after_opp.legal_moves)
            ranked_plans = sorted(
                opp_legal,
                key=lambda m: self.consequence.analyze_move(board_after_opp, m)["net_consequence"],
                reverse=True,
            )[:3]
            for pm in ranked_plans:
                p_info = self.consequence.analyze_move(board_after_opp, pm)
                tag = "capture" if p_info["captured_value"] > 0 else ("check" if p_info["gives_check"] else "pressure")
                planned_moves.append(f"{pm.uci()} ({tag})")

        # 3. How does this affect our game?
        our_color = not board_after_opp.turn if not board_after_opp.is_game_over(claim_draw=True) else chess.WHITE
        threat_impact = 0.0
        hanging_ours = []
        for sq, piece in board_after_opp.piece_map().items():
            if piece.color == our_color and piece.piece_type != chess.KING:
                if board_after_opp.is_attacked_by(not our_color, sq) and not board_after_opp.is_attacked_by(our_color, sq):
                    p_val = PIECE_WEIGHTS.get(piece.piece_type, 0.0)
                    threat_impact += 0.15 * p_val
                    hanging_ours.append(chess.square_name(sq))

        if board_after_opp.is_check():
            threat_impact += 0.35

        threat_impact = round(min(1.0, threat_impact), 3)
        if threat_impact >= 0.45:
            game_effect = f"High danger for us (impact {threat_impact}): urgent defense/counter needed; hanging squares: {hanging_ours or ['king check']}."
        elif threat_impact >= 0.15:
            game_effect = f"Moderate pressure (impact {threat_impact}): watch squares {hanging_ours} and opponent's planned replies."
        else:
            game_effect = f"Low immediate danger (impact {threat_impact}): position is stable; look for active counterplay."

        # Clear expectation for next cycle
        self.expected_move_uci = None

        return {
            "expected_move": expected_uci,
            "actual_move": actual_uci,
            "matched_expectation": matched,
            "why_not_expected": why_not_expected,
            "planned_moves": planned_moves,
            "threat_impact": threat_impact,
            "game_effect": game_effect,
        }
