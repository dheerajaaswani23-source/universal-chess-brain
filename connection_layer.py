import chess
from winning_intent import WinningIntentLayer


class FiveLayerConnectionEngine:
    """
    Traces 3 distinct candidate moves across a 5-step back-to-back sequence:
      Layer 1: My Move (scored with WinningIntentLayer: targets, aspiration, anti-drift)
      Layer 2: Opponent Reply
      Layer 3: My Counter-Move
      Layer 4: Opponent Follow-Up
      Layer 5: My Final Response
    """

    def __init__(self, branch_width: int = 2):
        self.branch_width = max(1, int(branch_width))
        self.intent_layer = WinningIntentLayer()

    def _outcome_score_for_color(self, board: chess.Board, my_color: chess.Color) -> float | None:
        if not board.is_game_over(claim_draw=True):
            return None
        res = board.result(claim_draw=True)
        if res == "1/2-1/2":
            return 0.0
        won = (res == "1-0" and my_color == chess.WHITE) or (res == "0-1" and my_color == chess.BLACK)
        return 1.0 if won else -1.0

    def _evaluate_leaf(self, board: chess.Board, my_color: chess.Color) -> float:
        term = self._outcome_score_for_color(board, my_color)
        if term is not None:
            return term

        enemy = not my_color
        piece_vals = {
            chess.PAWN: 1.0,
            chess.KNIGHT: 3.1,
            chess.BISHOP: 3.3,
            chess.ROOK: 5.0,
            chess.QUEEN: 9.0,
            chess.KING: 0.0,
        }
        mat_diff = 0.0
        for p in board.piece_map().values():
            v = piece_vals.get(p.piece_type, 0.0)
            mat_diff += v if p.color == my_color else -v

        # Check pressure on enemy king ring at the end of the 5-step sequence
        enemy_king_sq = board.king(enemy)
        king_pressure = 0.0
        if enemy_king_sq is not None:
            ring = chess.SquareSet(chess.BB_KING_ATTACKS[enemy_king_sq])
            king_pressure = 0.03 * sum(1 for sq in ring if board.is_attacked_by(my_color, sq))

        return max(-0.95, min(0.95, 0.08 * mat_diff + king_pressure))

    def _sample_moves(self, board: chess.Board, limit: int) -> list[chess.Move]:
        moves = list(board.legal_moves)
        if not moves:
            return []
        tactical = [m for m in moves if board.is_capture(m) or board.gives_check(m)]
        quiet = [m for m in moves if m not in tactical]
        return (tactical + quiet)[:limit]

    def trace_five_layers(self, board: chess.Board, my_move_1: chess.Move) -> dict:
        my_color = board.turn
        if my_move_1 not in board.legal_moves:
            return {
                "my_move_1": my_move_1.uci(),
                "opp_reply_1": None,
                "my_counter_2": None,
                "opp_reply_2": None,
                "my_final_3": None,
                "chain_path": my_move_1.uci(),
                "score": -1.0,
                "intent_stage": "",
                "intent_reason": "illegal move",
            }

        intent_info = self.intent_layer.score_winning_intent(board, my_move_1)

        board.push(my_move_1)
        try:
            term1 = self._outcome_score_for_color(board, my_color)
            if term1 is not None:
                return {
                    "my_move_1": my_move_1.uci(),
                    "opp_reply_1": "END",
                    "my_counter_2": None,
                    "opp_reply_2": None,
                    "my_final_3": None,
                    "chain_path": f"{my_move_1.uci()} -> [Game Over]",
                    "score": round(term1, 4),
                    "intent_stage": intent_info["stage"],
                    "intent_reason": intent_info["reason"],
                }

            opp_moves_1 = self._sample_moves(board, self.branch_width)
            best_opp1 = None
            best_my2 = None
            best_opp2 = None
            best_my3 = None
            worst_case_score = 999.0

            for opp1 in opp_moves_1:
                board.push(opp1)
                try:
                    term2 = self._outcome_score_for_color(board, my_color)
                    if term2 is not None:
                        val_after_step = term2
                        m2_uci, o2_uci, m3_uci = "END", None, None
                    else:
                        my_moves_2 = self._sample_moves(board, self.branch_width)
                        best_branch_for_my2 = -999.0
                        m2_uci, o2_uci, m3_uci = None, None, None

                        for my2 in my_moves_2:
                            board.push(my2)
                            try:
                                term3 = self._outcome_score_for_color(board, my_color)
                                if term3 is not None:
                                    seq_val = term3
                                    cur_o2, cur_m3 = "END", None
                                else:
                                    opp_moves_2 = self._sample_moves(board, self.branch_width)
                                    worst_for_me_after_o2 = 999.0
                                    cur_o2, cur_m3 = None, None

                                    for opp2 in opp_moves_2:
                                        board.push(opp2)
                                        try:
                                            term4 = self._outcome_score_for_color(board, my_color)
                                            if term4 is not None:
                                                step5_val = term4
                                                cur_m3_cand = "END"
                                            else:
                                                my_moves_3 = self._sample_moves(board, self.branch_width)
                                                best_m3_val = -999.0
                                                cur_m3_cand = None
                                                for my3 in my_moves_3:
                                                    board.push(my3)
                                                    try:
                                                        m3_val = self._evaluate_leaf(board, my_color)
                                                    finally:
                                                        board.pop()
                                                    if m3_val > best_m3_val:
                                                        best_m3_val = m3_val
                                                        cur_m3_cand = my3.uci()
                                                step5_val = best_m3_val if best_m3_val > -900 else self._evaluate_leaf(board, my_color)
                                        finally:
                                            board.pop()

                                        if step5_val < worst_for_me_after_o2:
                                            worst_for_me_after_o2 = step5_val
                                            cur_o2 = opp2.uci()
                                            cur_m3 = cur_m3_cand

                                    seq_val = worst_for_me_after_o2 if worst_for_me_after_o2 < 900 else self._evaluate_leaf(board, my_color)
                            finally:
                                board.pop()

                            if seq_val > best_branch_for_my2:
                                best_branch_for_my2 = seq_val
                                m2_uci, o2_uci, m3_uci = my2.uci(), cur_o2, cur_m3

                        val_after_step = best_branch_for_my2 if best_branch_for_my2 > -900 else self._evaluate_leaf(board, my_color)
                finally:
                    board.pop()

                if val_after_step < worst_case_score:
                    worst_case_score = val_after_step
                    best_opp1 = opp1.uci()
                    best_my2 = m2_uci
                    best_opp2 = o2_uci
                    best_my3 = m3_uci

            rollout_score = worst_case_score if worst_case_score < 900 else 0.0
            # Blend 5-layer lookahead result with winning intent (targets, aspiration, anti-drift)
            combined_score = max(-1.0, min(1.0, 0.55 * rollout_score + 0.45 * intent_info["intent_score"]))
            path_parts = [p for p in [my_move_1.uci(), best_opp1, best_my2, best_opp2, best_my3] if p]

            return {
                "my_move_1": my_move_1.uci(),
                "opp_reply_1": best_opp1,
                "my_counter_2": best_my2,
                "opp_reply_2": best_opp2,
                "my_final_3": best_my3,
                "chain_path": " -> ".join(path_parts),
                "score": round(combined_score, 4),
                "intent_stage": intent_info["stage"],
                "intent_reason": intent_info["reason"],
            }
        finally:
            board.pop()

    def choose_from_three_possibilities(self, board: chess.Board, candidate_moves: list[chess.Move]) -> dict:
        three_moves = candidate_moves[:3]
        evaluated = [self.trace_five_layers(board, mv) for mv in three_moves]
        evaluated.sort(key=lambda item: item["score"], reverse=True)
        return {
            "winner": evaluated[0] if evaluated else None,
            "possibilities": evaluated,
        }
