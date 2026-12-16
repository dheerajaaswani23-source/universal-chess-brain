import chess

# How valuable each piece is (in pawns)
PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.25,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0,
}

# The 4 most important squares in the middle of the board
CENTER_SQUARES = {chess.D4, chess.E4, chess.D5, chess.E5}
EXTENDED_CENTER = {
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.D4, chess.E4, chess.F4,
    chess.C5, chess.D5, chess.E5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
}


def evaluate_board_knowledge(board: chess.Board, perspective: chess.Color) -> float:
    """
    Gives the brain basic chess common sense from -1.0 (terrible) to +1.0 (winning):
    1. Who has more pieces?
    2. Who controls the center of the board?
    3. Are any pieces left unprotected (hanging) for the opponent to take for free?
    """
    if board.is_checkmate():
        return -1.0 if board.turn == perspective else 1.0
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0.0

    material = 0.0
    center_score = 0.0
    for sq, piece in board.piece_map().items():
        val = PIECE_VALUES.get(piece.piece_type, 0.0)
        sign = 1.0 if piece.color == perspective else -1.0
        material += sign * val

        if sq in CENTER_SQUARES:
            center_score += sign * 0.12
        elif sq in EXTENDED_CENTER:
            center_score += sign * 0.05

    # Check if any piece is attacked by the enemy and NOT protected by a friendly piece
    hanging_penalty = 0.0
    for sq, piece in board.piece_map().items():
        if piece.piece_type == chess.KING:
            continue
        enemy = not piece.color
        if board.is_attacked_by(enemy, sq) and not board.is_attacked_by(piece.color, sq):
            val = PIECE_VALUES.get(piece.piece_type, 0.0)
            sign = -1.0 if piece.color == perspective else 1.0
            hanging_penalty += sign * (0.35 * val)

    raw = 0.08 * material + center_score + hanging_penalty
    return max(-1.0, min(1.0, raw))
