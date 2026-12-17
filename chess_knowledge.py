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
    if file_idx not in (0, 1, 2, 5, 6, 7):
        return 0.0
    front_rank = rank + (1 if color == chess.WHITE else -1)
    if not (0 <= front_rank <= 7):
        return 0.0
    score = 0.0
    for df in (-1, 0, 1):
        f = file_idx + df
        if 0 <= f <= 7:
            p = board.piece_at(chess.square(f, front_rank))
            score += 0.09 if (p and p.piece_type == chess.PAWN and p.color == color) else -0.05
    return max(-0.25, min(0.28, score))


def _pawn_structure_score(board: chess.Board, color: chess.Color, is_endgame: bool) -> float:
    enemy = not color
    pawns_by_file = {f: [] for f in range(8)}
    for sq, piece in board.piece_map().items():
        if piece.color == color and piece.piece_type == chess.PAWN:
            pawns_by_file[chess.square_file(sq)].append(chess.square_rank(sq))

    score = 0.0
    for f, ranks in pawns_by_file.items():
        if not ranks:
            continue
        if len(ranks) > 1:
            score -= 0.10 * (len(ranks) - 1)
        adj_files = [af for af in (f - 1, f + 1) if 0 <= af <= 7]
        if not any(len(pawns_by_file[af]) > 0 for af in adj_files):
            score -= 0.09 * len(ranks)
        for r in ranks:
            ahead = range(r + 1, 8) if color == chess.WHITE else range(0, r)
            passed = all(er not in ahead for er in pawns_by_file[f]) and not any(
                ep.color == enemy
                and ep.piece_type == chess.PAWN
                and chess.square_file(sq) in adj_files
                and chess.square_rank(sq) in ahead
                for sq, ep in board.piece_map().items()
            )
            if passed:
                adv = r if color == chess.WHITE else (7 - r)
                mult = 1.8 if is_endgame else 1.0
                score += mult * (0.08 + 0.035 * max(0, adv - 1))
    return max(-0.6, min(0.7, score))


def _development_and_king_activity(board: chess.Board, color: chess.Color, is_endgame: bool) -> float:
    enemy = not color
    score = 0.0
    home_rank = 0 if color == chess.WHITE else 7
    for sq, piece in board.piece_map().items():
        if piece.color != color:
            continue
        r, f = chess.square_rank(sq), chess.square_file(sq)
        if piece.piece_type in (chess.KNIGHT, chess.BISHOP) and r != home_rank:
            score += 0.08 if board.fullmove_number <= 14 else 0.03
        elif piece.piece_type == chess.QUEEN and board.fullmove_number <= 7 and r != home_rank:
            score -= 0.12
        elif piece.piece_type == chess.KING:
            if is_endgame:
                dist_center = abs(f - 3.5) + abs(r - 3.5)
                score += max(-0.15, 0.22 - 0.05 * dist_center)
            elif board.fullmove_number > 8 and f in (3, 4) and r == home_rank:
                score -= 0.14

    ek_sq = board.king(enemy)
    if ek_sq is not None:
        ring = chess.SquareSet(chess.BB_KING_ATTACKS[ek_sq])
        score += 0.035 * sum(1 for rsq in ring if board.is_attacked_by(color, rsq))
    return max(-0.6, min(0.6, score))


def evaluate_board_knowledge(board: chess.Board, perspective: chess.Color) -> float:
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

    material = center_score = hanging_penalty = 0.0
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

    our_ctrl = enemy_ctrl = 0
    for sq in chess.SQUARES:
        us_a = len(board.attackers(perspective, sq))
        th_a = len(board.attackers(enemy, sq))
        if us_a > th_a:
            our_ctrl += 1
        elif th_a > us_a:
            enemy_ctrl += 1

    raw = (
        0.085 * material
        + center_score
        + hanging_penalty
        + 0.014 * (our_ctrl - enemy_ctrl)
        + (_pawn_shield_score(board, perspective) - _pawn_shield_score(board, enemy))
        + (_pawn_structure_score(board, perspective, is_endgame) - _pawn_structure_score(board, enemy, is_endgame))
        + (_development_and_king_activity(board, perspective, is_endgame) - _development_and_king_activity(board, enemy, is_endgame))
        + (-0.20 if (board.is_check() and board.turn == perspective) else (0.20 if board.is_check() else 0.0))
    )
    return max(-1.0, min(1.0, raw))
