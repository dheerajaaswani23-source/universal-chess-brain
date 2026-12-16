import chess
from consequence_layer import ConsequenceThinkingLayer


class ConnectionThinkingLayer:
    """
    Connection thinking layer:
    For a candidate move (My Move), simulates the opponent's strongest/most-likely
    reply (Opponent Move) and then checks the best follow-up response (My Response).
    """

    def __init__(self, max_replies: int = 4, max_responses: int = 4):
        self.max_replies = max(1, int(max_replies))
        self.max_responses = max(1, int(max_responses))
        self.consequence = ConsequenceThinkingLayer()

    def _quick_move_score(self, board: chess.Board, move: chess.Move) -> float:
        return self.consequence.analyze_move(board, move)["net_consequence"]

    def trace_chain(self, board: chess.Board, my_move: chess.Move) -> dict:
        if my_move not in board.legal_moves:
            return {
                "my_move": my_move.uci(),
                "opponent_reply": None,
                "my_response": None,
                "chain_score": -1.0,
            }

        my_color = board.turn
        first_step = self.consequence.analyze_move(board, my_move)

        board.push(my_move)
        try:
            if board.is_game_over(claim_draw=True):
                res = board.result(claim_draw=True)
                score = 1.0 if ((res == "1-0" and my_color == chess.WHITE) or (res == "0-1" and my_color == chess.BLACK)) else 0.0
                return {
                    "my_move": my_move.uci(),
                    "opponent_reply": None,
                    "my_response": None,
                    "chain_score": round(score, 4),
                    "first_step": first_step,
                }

            opp_moves = list(board.legal_moves)
            # Rank opponent moves from the opponent's perspective (highest consequence for opponent)
            opp_ranked = sorted(
                opp_moves,
                key=lambda m: self._quick_move_score(board, m),
                reverse=True,
            )[: self.max_replies]

            worst_chain_for_me = 999.0
            best_opp_reply = None
            best_my_counter = None

            for opp_move in opp_ranked:
                board.push(opp_move)
                try:
                    if board.is_game_over(claim_draw=True):
                        res = board.result(claim_draw=True)
                        if res == "1/2-1/2":
                            chain_val = 0.0
                        else:
                            won = (res == "1-0" and my_color == chess.WHITE) or (res == "0-1" and my_color == chess.BLACK)
                            chain_val = 1.0 if won else -1.0
                        counter_uci = None
                    else:
                        my_counters = list(board.legal_moves)
                        # Pick my best counter-move after opponent's reply
                        best_c_move = None
                        best_c_score = -999.0
                        for cm in my_counters[: 25]:
                            c_info = self.consequence.analyze_move(board, cm)
                            if c_info["net_consequence"] > best_c_score:
                                best_c_score = c_info["net_consequence"]
                                best_c_move = cm
                        counter_uci = best_c_move.uci() if best_c_move else None
                        # Blend immediate move consequence, opponent threat, and my counter-response
                        chain_val = max(
                            -1.0,
                            min(1.0, 0.45 * first_step["net_consequence"] + 0.55 * best_c_score),
                        )
                finally:
                    board.pop()

                if chain_val < worst_chain_for_me:
                    worst_chain_for_me = chain_val
                    best_opp_reply = opp_move.uci()
                    best_my_counter = counter_uci

            return {
                "my_move": my_move.uci(),
                "opponent_reply": best_opp_reply,
                "my_response": best_my_counter,
                "chain_score": round(worst_chain_for_me if worst_chain_for_me < 900 else 0.0, 4),
                "first_step": first_step,
            }
        finally:
            board.pop()
