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
    """
    Teaches the brain *how to play to win* rather than just drifting or reacting:
    1. Aspiration Stage: Sets a clear phase goal (Develop & Seize Center -> Hunt Targets -> Corner King).
    2. Target Focus: Finds weak enemy pieces and the enemy king's ring, rewarding moves that pressure them.
    3. Distraction Filter: Penalizes aimless king wandering or passive edge moves when real targets exist.
    """

    def diagnose_aspiration(self, board: chess.Board, my_color: chess.Color) -> dict:
        enemy = not my_color
        non_pawn_pieces = [
            p for p in board.piece_map().values()
            if p.piece_type not in (chess.PAWN, chess.KING)
        ]
        total_material = sum(PIECE_POINTS[p.piece_type] for p in non_pawn_pieces)

        if board.fullmove_number <= 10 and total_material > 44:
            stage = "STAGE 1 - SEIZE CENTER & DEVELOP"
            aspiration = "Bring knights/bishops into play, control d4/e4/d5/e5, and keep the king safe."
        elif total_material > 20:
            stage = "STAGE 2 - HUNT WEAK TARGETS & KING PRESSURE"
            aspiration = "Aim pieces at undefended enemy pieces and the squares around the enemy king."
        else:
            stage = "STAGE 3 - CONVERT & CORNER ENEMY KING"
            aspiration = "Advance pawns toward promotion, activate your king, and shrink the enemy king's escape squares."

        # Identify concrete targets on the enemy side
        enemy_king_sq = board.king(enemy)
        king_ring = set(chess.SquareSet(chess.BB_KING_ATTACKS[enemy_king_sq])) if enemy_king_sq is not None else set()

        weak_targets = []
        for sq, piece in board.piece_map().items():
            if piece.color == enemy and piece.piece_type != chess.KING:
                att = len(board.attackers(my_color, sq))
                defn = len(board.attackers(enemy, sq))
                if defn == 0 or att > defn:
                    weak_targets.append((sq, piece.piece_type))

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

        focus_score = 0.0
        reasons = []

        # 1. Reward striking a weak/undefended target
        if captured_piece is not None:
            gain = PIECE_POINTS.get(captured_piece.piece_type, 1.0)
            focus_score += 0.16 * gain
            reasons.append(f"captures target on {chess.square_name(move.to_square)}")
        elif move.to_square in weak_squares:
            focus_score += 0.18
            reasons.append(f"pressures weak target on {chess.square_name(move.to_square)}")

        # 2. Reward aiming at the enemy King's ring or giving check
        if gives_check:
            focus_score += 0.22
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

            # Count how many king-ring squares we newly attack after this move
            ring_attacks = sum(1 for sq in king_ring if board_before.is_attacked_by(my_color, sq))
            focus_score += 0.045 * ring_attacks
            if ring_attacks >= 2:
                reasons.append(f"aims at {ring_attacks} squares around enemy king")

            # Count how many weak enemy pieces we now attack
            new_target_locks = sum(1 for sq in weak_squares if board_before.is_attacked_by(my_color, sq))
            focus_score += 0.07 * new_target_locks

            # Stage-specific aspiration bonuses & distraction penalties
            if "STAGE 1" in plan["stage"]:
                if is_castling:
                    focus_score += 0.28
                    reasons.append("castles king to safety")
                elif moving_piece and moving_piece.piece_type == chess.KING:
                    # Do NOT wander the king in the opening
                    focus_score -= 0.35
                    reasons.append("avoids aimless opening king move")

                if moving_piece and moving_piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                    home_rank = 0 if my_color == chess.WHITE else 7
                    if chess.square_rank(move.from_square) == home_rank:
                        focus_score += 0.18
                        reasons.append("develops piece off back rank")

                if move.to_square in CENTER:
                    focus_score += 0.16
                    reasons.append("claims center square")

                # Ignore aimless edge-file (a/h) pawn pushes early
                if moving_piece and moving_piece.piece_type == chess.PAWN:
                    file_idx = chess.square_file(move.from_square)
                    if file_idx in (0, 7):
                        focus_score -= 0.18
                        reasons.append("avoids distracting edge pawn push")

            elif "STAGE 3" in plan["stage"]:
                # In the endgame, push pawns forward and shrink enemy king escape moves
                if moving_piece and moving_piece.piece_type == chess.PAWN:
                    rank = chess.square_rank(move.to_square)
                    progress = rank if my_color == chess.WHITE else (7 - rank)
                    focus_score += 0.05 * progress
                    reasons.append("advances endgame pawn")

                if enemy_king_sq is not None:
                    opp_king_escapes = sum(
                        1 for sq in king_ring
                        if not board_before.is_attacked_by(my_color, sq)
                    )
                    if opp_king_escapes <= 3:
                        focus_score += 0.18
                        reasons.append("restricts enemy king escape squares")

            # Safety check: don't blindly throw the moving piece onto an undefended attacked square
            if moving_piece and moving_piece.piece_type != chess.KING:
                att_by_enemy = len(board_before.attackers(enemy, move.to_square))
                def_by_us = len(board_before.attackers(my_color, move.to_square))
                m_val = PIECE_POINTS.get(moving_piece.piece_type, 1.0)
                c_val = PIECE_POINTS.get(captured_piece.piece_type, 0.0) if captured_piece else 0.0
                if att_by_enemy > 0 and def_by_us == 0 and c_val < m_val:
                    focus_score -= 0.22 * m_val
                    reasons.append("penalized: leaves piece undefended")
        finally:
            board_before.pop()

        clamped = max(-1.0, min(1.0, focus_score))
        return {
            "move": move.uci(),
            "intent_score": round(clamped, 4),
            "stage": plan["stage"],
            "aspiration": plan["aspiration"],
            "reason": ", ".join(reasons) if reasons else "standard positional move",
        }
