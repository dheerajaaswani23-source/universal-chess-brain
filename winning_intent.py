import chess

PIECE_POINTS = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.1,
    chess.BISHOP: 3.3,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}
CENTER = {chess.D4, chess.E4, chess.D5, chess.E5}


class WinningIntentLayer:
    def diagnose_aspiration(self, board: chess.Board, my_color: chess.Color) -> dict:
        enemy = not my_color
        non_pawn_pieces = [
            p for p in board.piece_map().values()
            if p.piece_type not in (chess.PAWN, chess.KING)
        ]
        total_material = sum(PIECE_POINTS[p.piece_type] for p in non_pawn_pieces)

        if board.fullmove_number <= 10 and total_material > 44:
            stage = "STAGE 1 - SEIZE CENTER & DEVELOP"
            aspiration = "Develop minor pieces, contest d4/e4/d5/e5, and castle safely."
        elif total_material > 20:
            stage = "STAGE 2 - HUNT WEAK TARGETS & KING PRESSURE"
            aspiration = "Target undefended enemy pieces and squares around the enemy king."
        else:
            stage = "STAGE 3 - CONVERT & CORNER ENEMY KING"
            aspiration = "Push pawns toward promotion, deliver checks, and shrink enemy king escape squares."

        enemy_king_sq = board.king(enemy)
        king_ring = set(chess.SquareSet(chess.BB_KING_ATTACKS[enemy_king_sq])) if enemy_king_sq is not None else set()
        weak_targets = [
            (sq, piece.piece_type)
            for sq, piece in board.piece_map().items()
            if piece.color == enemy
            and piece.piece_type != chess.KING
            and (len(board.attackers(enemy, sq)) == 0 or len(board.attackers(my_color, sq)) > len(board.attackers(enemy, sq)))
        ]
        return {
            "stage": stage,
            "aspiration": aspiration,
            "enemy_king_sq": enemy_king_sq,
            "king_ring": king_ring,
            "weak_targets": weak_targets,
        }

    def score_winning_intent(self, board_before: chess.Board, move: chess.Move) -> dict:
        my_color = board_before.turn
        enemy = not my_color
        plan = self.diagnose_aspiration(board_before, my_color)

        moving_piece = board_before.piece_at(move.from_square)
        captured_piece = board_before.piece_at(move.to_square)
        gives_check = board_before.gives_check(move)
        is_castling = board_before.is_castling(move)
        weak_squares = {sq for sq, _ in plan["weak_targets"]}
        king_ring = plan["king_ring"]
        enemy_king_sq = plan["enemy_king_sq"]

        score = 0.0
        reasons = []

        if captured_piece is not None:
            gain = PIECE_POINTS.get(captured_piece.piece_type, 1.0)
            score += 0.16 * gain
            reasons.append(f"captures target on {chess.square_name(move.to_square)}")
        elif move.to_square in weak_squares:
            score += 0.18
            reasons.append(f"pressures weak target on {chess.square_name(move.to_square)}")

        if gives_check:
            score += 0.25 if "STAGE 3" in plan["stage"] else 0.20
            reasons.append("checks enemy king")

        board_before.push(move)
        try:
            if board_before.is_checkmate():
                return {
                    "move": move.uci(),
                    "intent_score": 1.0,
                    "stage": plan["stage"],
                    "aspiration": plan["aspiration"],
                    "reason": "DELIVERS CHECKMATE!",
                }

            ring_attacks = sum(1 for sq in king_ring if board_before.is_attacked_by(my_color, sq))
            score += 0.045 * ring_attacks
            if ring_attacks >= 2:
                reasons.append(f"aims at {ring_attacks} squares around enemy king")

            if "STAGE 1" in plan["stage"]:
                if is_castling:
                    score += 0.28
                    reasons.append("castles king to safety")
                elif moving_piece and moving_piece.piece_type == chess.KING:
                    score -= 0.35
                    reasons.append("avoids aimless opening king move")
                if moving_piece and moving_piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                    home_rank = 0 if my_color == chess.WHITE else 7
                    if chess.square_rank(move.from_square) == home_rank:
                        score += 0.18
                        reasons.append("develops piece off back rank")
                if move.to_square in CENTER:
                    score += 0.16
                    reasons.append("claims center square")
                if moving_piece and moving_piece.piece_type == chess.PAWN and chess.square_file(move.from_square) in (0, 7):
                    score -= 0.18
                    reasons.append("avoids distracting edge pawn push")

            elif "STAGE 3" in plan["stage"]:
                if moving_piece and moving_piece.piece_type == chess.PAWN:
                    rank = chess.square_rank(move.to_square)
                    progress = rank if my_color == chess.WHITE else (7 - rank)
                    score += 0.08 * progress
                    reasons.append("pushes endgame pawn forward")
                if enemy_king_sq is not None:
                    escapes = sum(1 for sq in king_ring if not board_before.is_attacked_by(my_color, sq))
                    if escapes <= 2:
                        score += 0.24
                        reasons.append("corners enemy king")

            if moving_piece and moving_piece.piece_type != chess.KING:
                att_e = len(board_before.attackers(enemy, move.to_square))
                def_u = len(board_before.attackers(my_color, move.to_square))
                m_val = PIECE_POINTS.get(moving_piece.piece_type, 1.0)
                c_val = PIECE_POINTS.get(captured_piece.piece_type, 0.0) if captured_piece else 0.0
                if att_e > 0 and def_u == 0 and c_val < m_val:
                    score -= 0.22 * m_val
                    reasons.append("penalized: leaves piece undefended")
        finally:
            board_before.pop()

        return {
            "move": move.uci(),
            "intent_score": round(max(-1.0, min(1.0, score)), 4),
            "stage": plan["stage"],
            "aspiration": plan["aspiration"],
            "reason": ", ".join(reasons) if reasons else "standard positional move",
        }
