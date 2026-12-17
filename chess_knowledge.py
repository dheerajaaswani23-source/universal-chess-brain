import chess

PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.15,
    chess.BISHOP: 3.35,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

CENTER_SQUARES = {chess.D4, chess.E4, chess.D5, chess.E5}
EXTENDED_CENTER = {
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.D4, chess.E4, chess.F4,
    chess.C5, chess.D5, chess.E5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
}


def _pawn_shield_score(board: chess.Board, color: chess.Color) -> float:
    king_sq = board.king(color)
    if king_sq is None:
        return 0.0
    rank = chess.square_rank(king_sq)
    file_idx = chess.square_file(king_sq)
    # Only reward shield when king is castled/sheltered on back/second rank (not center e1/e8 late opening)
    if file_idx not in (0, 1, 2, 5, 6, 7):
        return 0.0
    shield_dir = 1 if color == chess.WHITE else -1
    front_rank = rank + shield_dir
    if not (0 <= front_rank <= 7):
        return 0.0

    score = 0.0
    for df in (-1, 0, 1):
        f = file_idx + df
        if 0 <= f <= 7:
            sq = chess.square(f, front_rank)
            p = board.piece_at(sq)
            if p is not None and p.piece_type == chess.PAWN and p.color == color:
                score += 0.09
            else:
                score -= 0.05
    return max(-0.25, min(0.28, score))


def _pawn_structure_score(board: chess.Board, color: chess.Color, is_endgame: bool) -> float:
    enemy = not color
    pawns_by_file: dict[int, list[int]] = {f: [] for f in range(8)}
    for sq, piece in board.piece_map().items():
        if piece.color == color and piece.piece_type == chess.PAWN:
            pawns_by_file[chess.square_file(sq)].append(chess.square_rank(sq))

    score = 0.0
    for f, ranks in pawns_by_file.items():
        if not ranks:
            continue
        # Doubled pawns penalty
        if len(ranks) > 1:
            score -= 0.10 * (len(ranks) - 1)

        # Isolated pawn check (no friendly pawns on adjacent files)
        adj_files = [af for af in (f - 1, f + 1) if 0 <= af <= 7]
        has_adj_pawn = any(len(pawns_by_file[af]) > 0 for af in adj_files)
        if not has_adj_pawn:
            score -= 0.09 * len(ranks)

        # Passed pawn check (no enemy pawns ahead on same or adjacent files)
        for r in ranks:
            is_passed = True
            ahead_ranks = range(r + 1, 8) if color == chess.WHITE else range(0, r)
            for check_f in ([f] + adj_files):
                for er in pawns_by_file[check_f] if check_f == f else []:
                    if er in ahead_ranks:
                        is_passed = False
                        break
                if check_f != f:
                    for sq, ep in board.piece_map().items():
                        if (
                            ep.color == enemy
                            and ep.piece_type == chess.PAWN
                            and chess.square_file(sq) == check_f
                            and chess.square_rank(sq) in ahead_ranks
                        ):
                            is_passed = False
                            break
                if not is_passed:
                    break

            if is_passed:
                advancement = r if color == chess.WHITE else (7 - r)
                stage_mult = 1.8 if is_endgame else 1.0
                score += stage_mult * (0.08 + 0.035 * max(0, advancement - 1))

    return max(-0.6, min(0.7, score))


def _development_and_king_activity(board: chess.Board, color: chess.Color, is_endgame: bool) -> float:
    enemy = not color
    score = 0.0
    home_rank = 0 if color == chess.WHITE else 7

    for sq, piece in board.piece_map().items():
        if piece.color != color:
            continue
        r = chess.square_rank(sq)
        f = chess.square_file(sq)

        if piece.piece_type in (chess.KNIGHT, chess.BISHOP):
            if r != home_rank:
                score += 0.08 if board.fullmove_number <= 14 else 0.03
        elif piece.piece_type == chess.QUEEN:
            if board.fullmove_number <= 7 and r != home_rank:
                score -= 0.12
        elif piece.piece_type == chess.KING:
            if is_endgame:
                # Reward centralizing king in endgame (distance from center d4/e4/d5/e5)
                dist_center = abs(f - 3.5) + abs(r - 3.5)
                score += max(-0.15, 0.22 - 0.05 * dist_center)
            else:
                # Penalize exposed king in center after opening moves
                if board.fullmove_number > 8 and f in (3, 4) and r == home_rank:
                    score -= 0.14

    # Enemy king ring pressure
    ek_sq = board.king(enemy)
    if ek_sq is not None:
        ring = chess.SquareSet(chess.BB_KING_ATTACKS[ek_sq])
        ring_att = sum(1 for rsq in ring if board.is_attacked_by(color, rsq))
        score += 0.035 * ring_att

    return max(-0.6, min(0.6, score))


def evaluate_board_knowledge(board: chess.Board, perspective: chess.Color) -> float:
    """
    Comprehensive board evaluation from `perspective`'s point of view in [-1.0, +1.0],
    covering material, pawn structure, king safety/shield, piece activity, and endgame king play.
    """
    if board.is_checkmate():
        return -1.0 if board.turn == perspective else 1.0
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0.0

    enemy = not perspective
    non_pawn_enemy = sum(
        PIECE_VALUES[p.piece_type]
        for p in board.piece_map().values()
        if p.color == enemy and p.piece_type not in (chess.PAWN, chess.KING)
    )
    is_endgame = non_pawn_enemy <= 10.0

    material = 0.0
    center_score = 0.0
    hanging_penalty = 0.0

    for sq, piece in board.piece_map().items():
        val = PIECE_VALUES.get(piece.piece_type, 0.0)
        sign = 1.0 if piece.color == perspective else -1.0
        material += sign * val

        if sq in CENTER_SQUARES:
            center_score += sign * 0.12
        elif sq in EXTENDED_CENTER:
            center_score += sign * 0.04

        if piece.piece_type != chess.KING:
            opp_att = len(board.attackers(enemy, sq))
            our_def = len(board.attackers(piece.color, sq))
            if opp_att > 0 and our_def == 0:
                hanging_penalty += sign * (-0.42 * val)
            elif opp_att > our_def:
                hanging_penalty += sign * (-0.18 * val)

    # Mobility / square control across all 64 squares
    our_ctrl = 0
    enemy_ctrl = 0
    for sq in chess.SQUARES:
        us_a = len(board.attackers(perspective, sq))
        th_a = len(board.attackers(enemy, sq))
        if us_a > th_a:
            our_ctrl += 1
        elif th_a > us_a:
            enemy_ctrl += 1
    mobility_score = 0.014 * (our_ctrl - enemy_ctrl)

    shield_diff = _pawn_shield_score(board, perspective) - _pawn_shield_score(board, enemy)
    structure_diff = _pawn_structure_score(board, perspective, is_endgame) - _pawn_structure_score(
        board, enemy, is_endgame
    )
    dev_king_diff = _development_and_king_activity(board, perspective, is_endgame) - _development_and_king_activity(
        board, enemy, is_endgame
    )

    check_term = 0.0
    if board.is_check():
        check_term = -0.20 if board.turn == perspective else 0.20

    raw = (
        0.085 * material
        + center_score
        + hanging_penalty
        + mobility_score
        + shield_diff
        + structure_diff
        + dev_king_diff
        + check_term
    )
    return max(-1.0, min(1.0, raw))
