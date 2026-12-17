import chess
from chess_knowledge import evaluate_board_knowledge
from winning_intent import WinningIntentLayer


class FiveLayerConnectionEngine:
    def __init__(self, branch_width: int = 3):
        self.branch_width = max(2, int(branch_width))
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
        return term if term is not None else evaluate_board_knowledge(board, my_color)

    def _is_mate_after(self, board: chess.Board, move: chess.Move) -> bool:
        board.push(move)
        try:
            return board.is_checkmate()
        finally:
            board.pop()

    def _sample_moves(self, board: chess.Board, limit: int) -> list[chess.Move]:
        moves = list(board.legal_moves)
        if not moves:
            return []
        mates = [m for m in moves if board.gives_check(m) and self._is_mate_after(board, m)]
        if mates:
            return mates[:limit]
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

            best_opp1 = best_my2 = best_opp2 = best_my3 = None
            worst_case_score = 999.0

            for opp1 in self._sample_moves(board, self.branch_width):
                board.push(opp1)
                try:
                    term2 = self._outcome_score_for_color(board, my_color)
                    if term2 is not None:
                        val_after_step = term2
                        m2_uci, o2_uci, m3_uci = "END", None, None
                    else:
                        best_branch_for_my2 = -999.0
                        m2_uci = o2_uci = m3_uci = None
                        for my2 in self._sample_moves(board, self.branch_width):
                            board.push(my2)
                            try:
                                term3 = self._outcome_score_for_color(board, my_color)
                                if term3 is not None:
                                    seq_val = term3
                                    cur_o2, cur_m3 = "END", None
                                else:
                                    worst_for_me_after_o2 = 999.0
                                    cur_o2 = cur_m3 = None
                                    for opp2 in self._sample_moves(board, self.branch_width):
                                        board.push(opp2)
                                        try:
                                            term4 = self._outcome_score_for_color(board, my_color)
                                            if term4 is not None:
                                                step5_val = term4
                                                cur_m3_cand = "END"
                                            else:
                                                best_m3_val = -999.0
                                                cur_m3_cand = None
                                                for my3 in self._sample_moves(board, self.branch_width):
                                                    board.push(my3)
                                                    try:
                                                        m3_val = self._evaluate_leaf(board, my_color)
                                                    finally:
                                                        board.pop()
                                                    if m3_val > best_m3_val:
                                                        best_m3_val = m3_val
                                                        cur_m3_cand = my3.uci()
                                                step5_val = (
                                                    best_m3_val
                                                    if best_m3_val > -900
                                                    else self._evaluate_leaf(board, my_color)
                                                )
                                        finally:
                                            board.pop()
                                        if step5_val < worst_for_me_after_o2:
                                            worst_for_me_after_o2 = step5_val
                                            cur_o2, cur_m3 = opp2.uci(), cur_m3_cand
                                    seq_val = (
                                        worst_for_me_after_o2
                                        if worst_for_me_after_o2 < 900
                                        else self._evaluate_leaf(board, my_color)
                                    )
                            finally:
                                board.pop()
                            if seq_val > best_branch_for_my2:
                                best_branch_for_my2 = seq_val
                                m2_uci, o2_uci, m3_uci = my2.uci(), cur_o2, cur_m3
                        val_after_step = (
                            best_branch_for_my2
                            if best_branch_for_my2 > -900
                            else self._evaluate_leaf(board, my_color)
                        )
                finally:
                    board.pop()
                if val_after_step < worst_case_score:
                    worst_case_score = val_after_step
                    best_opp1, best_my2, best_opp2, best_my3 = opp1.uci(), m2_uci, o2_uci, m3_uci

            rollout_score = worst_case_score if worst_case_score < 900 else 0.0
            combined_score = max(-1.0, min(1.0, 0.65 * rollout_score + 0.35 * intent_info["intent_score"]))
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
        evaluated = [self.trace_five_layers(board, mv) for mv in candidate_moves[:3]]
        evaluated.sort(key=lambda item: item["score"], reverse=True)
        return {"winner": evaluated[0] if evaluated else None, "possibilities": evaluated}
