import chess

PIECE_WEIGHTS = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.1,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}


class ConsequenceThinkingLayer:
    """
    Evaluates the direct and immediate ripple consequences of a candidate move
    from the perspective of the player making the move.
    """

    def analyze_move(self, board: chess.Board, move: chess.Move) -> dict:
        mover = board.turn
        enemy = not mover

        captured_piece = board.piece_at(move.to_square)
        captured_val = PIECE_WEIGHTS.get(captured_piece.piece_type, 0.0) if captured_piece else 0.0
        moving_piece = board.piece_at(move.from_square)
        moving_val = PIECE_WEIGHTS.get(moving_piece.piece_type, 0.0) if moving_piece else 0.0

        gives_check = board.gives_check(move)

        board.push(move)
        try:
            # 1. Did the moved piece land on a square attacked by the opponent?
            enemy_attackers_on_dest = len(board.attackers(enemy, move.to_square))
            our_defenders_on_dest = len(board.attackers(mover, move.to_square))
            immediate_hang_risk = 0.0
            if moving_piece and moving_piece.piece_type != chess.KING:
                if enemy_attackers_on_dest > 0 and our_defenders_on_dest == 0:
                    immediate_hang_risk = moving_val
                elif enemy_attackers_on_dest > our_defenders_on_dest:
                    immediate_hang_risk = 0.5 * moving_val

            # 2. Did moving away leave another friendly piece suddenly undefended?
            exposed_ally_value = 0.0
            for sq, piece in board.piece_map().items():
                if piece.color == mover and piece.piece_type != chess.KING and sq != move.to_square:
                    if board.is_attacked_by(enemy, sq) and not board.is_attacked_by(mover, sq):
                        exposed_ally_value += 0.4 * PIECE_WEIGHTS.get(piece.piece_type, 0.0)

            # 3. Did our move create new attacks on valuable enemy pieces?
            new_threats_value = 0.0
            for sq, piece in board.piece_map().items():
                if piece.color == enemy and piece.piece_type != chess.KING:
                    if board.is_attacked_by(mover, sq):
                        new_threats_value += 0.25 * PIECE_WEIGHTS.get(piece.piece_type, 0.0)

            is_mate_for_mover = board.is_checkmate()
        finally:
            board.pop()

        if is_mate_for_mover:
            net_consequence = 1.0
        else:
            raw = (
                0.14 * captured_val
                + (0.12 if gives_check else 0.0)
                + 0.08 * new_threats_value
                - 0.16 * immediate_hang_risk
                - 0.14 * exposed_ally_value
            )
            net_consequence = max(-1.0, min(1.0, raw))

        return {
            "move": move.uci(),
            "net_consequence": round(net_consequence, 4),
            "captured_value": captured_val,
            "gives_check": gives_check,
            "immediate_hang_risk": round(immediate_hang_risk, 2),
            "exposed_ally_value": round(exposed_ally_value, 2),
            "new_threats_value": round(new_threats_value, 2),
        }
