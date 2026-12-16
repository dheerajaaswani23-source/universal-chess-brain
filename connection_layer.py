import chess


class FiveLayerConnectionEngine:
    """
    Traces 3 distinct candidate moves across a 5-step back-to-back sequence:
      Layer 1: My Move
      Layer 2: Opponent Reply
      Layer 3: My Counter-Move
      Layer 4: Opponent Follow-Up
      Layer 5: My Final Response
    Scores each full 5-layer possibility and selects the strongest option.
    """

    def __init__(self, branch_width: int = 2):
        # How many top replies/counters to test at each step (kept small so 5 layers stay fast)
        self.branch_width = max(1, int(branch_width))

    def _outcome_score_for_color(self, board: chess.Board, my_color: chess.Color) -> float | None:
        if not board.is_game_over(claim_draw=True):
            return None
        res = board.result(claim_draw=True)
        if res == "1/2-1/2":
            return 0.0
        won = (res == "1-0" and my_color == chess.WHITE) or (res == "0-1" and my_color == chess.BLACK)
        return 1.0 if won else -1.0

    def _quick_heuristic(self, board: chess.Board, my_color: chess.Color) -> float:
        term = self._outcome_score_for_color(board, my_color)
        if term is not None:
            return term
        # Purely structural/mobility balance (no chess_knowledge.py dependency)
        my_moves = board.legal_moves.count() if board.turn == my_color else 0
        opp_moves = board.legal_moves.count() if board.turn != my_color else 0
        my_pieces = len([p for p in board.piece_map().values() if p.color == my_color])
        opp_pieces = len([p for p in board.piece_map().values() if p.color != my_color])
        mobility_diff = (my_moves - opp_moves) * 0.01
        piece_diff = (my_pieces - opp_pieces) * 0.06
        return max(-0.95, min(0.95, piece_diff + mobility_diff))

    def _sample_moves(self, board: chess.Board, limit: int) -> list[chess.Move]:
        moves = list(board.legal_moves)
        if not moves:
            return []
        # Prioritize captures and checks first so important replies aren't skipped
        tactical = [m for m in moves if board.is_capture(m) or board.gives_check(m)]
        quiet = [m for m in moves if m not in tactical]
        ordered = (tactical + quiet)[:limit]
        return ordered

    def trace_five_layers(self, board: chess.Board, my_move_1: chess.Move) -> dict:
        """
        Traces one candidate move through all 5 back-to-back steps:
        My1 -> Opp1 -> My2 -> Opp2 -> My3
        """
        my_color = board.turn
        chain_labels = [my_move_1.uci()]

        if my_move_1 not in board.legal_moves:
            return {
                "my_move_1": my_move_1.uci(),
                "opp_reply_1": None,
                "my_counter_2": None,
                "opp_reply_2": None,
                "my_final_3": None,
                "chain_path": " -> ".join(chain_labels),
                "score": -1.0,
            }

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
                                                        m3_val = self._quick_heuristic(board, my_color)
                                                    finally:
                                                        board.pop()
                                                    if m3_val > best_m3_val:
                                                        best_m3_val = m3_val
                                                        cur_m3_cand = my3.uci()
                                                step5_val = best_m3_val if best_m3_val > -900 else self._quick_heuristic(board, my_color)
                                        finally:
                                            board.pop()

                                        if step5_val < worst_for_me_after_o2:
                                            worst_for_me_after_o2 = step5_val
                                            cur_o2 = opp2.uci()
                                            cur_m3 = cur_m3_cand

                                    seq_val = worst_for_me_after_o2 if worst_for_me_after_o2 < 900 else self._quick_heuristic(board, my_color)
                            finally:
                                board.pop()

                            if seq_val > best_branch_for_my2:
                                best_branch_for_my2 = seq_val
                                m2_uci, o2_uci, m3_uci = my2.uci(), cur_o2, cur_m3

                        val_after_step = best_branch_for_my2 if best_branch_for_my2 > -900 else self._quick_heuristic(board, my_color)
                finally:
                    board.pop()

                # Assume opponent tries to minimize our score across their replies
                if val_after_step < worst_case_score:
                    worst_case_score = val_after_step
                    best_opp1 = opp1.uci()
                    best_my2 = m2_uci
                    best_opp2 = o2_uci
                    best_my3 = m3_uci

            final_score = worst_case_score if worst_case_score < 900 else 0.0
            path_parts = [p for p in [my_move_1.uci(), best_opp1, best_my2, best_opp2, best_my3] if p]
            return {
                "my_move_1": my_move_1.uci(),
                "opp_reply_1": best_opp1,
                "my_counter_2": best_my2,
                "opp_reply_2": best_opp2,
                "my_final_3": best_my3,
                "chain_path": " -> ".join(path_parts),
                "score": round(final_score, 4),
            }
        finally:
            board.pop()

    def choose_from_three_possibilities(self, board: chess.Board, candidate_moves: list[chess.Move]) -> dict:
        """
        Takes up to 3 distinct candidate moves, runs the 5-layer sequence on each,
        and picks the best possibility.
        """
        three_moves = candidate_moves[:3]
        evaluated = []
        for mv in three_moves:
            trace = self.trace_five_layers(board, mv)
            evaluated.append(trace)

        evaluated.sort(key=lambda item: item["score"], reverse=True)
        winner = evaluated[0] if evaluated else None
        return {
            "winner": winner,
            "possibilities": evaluated,
        }
