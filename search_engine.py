"""Alpha-beta search engine with quiescence search, transposition table, and iterative deepening."""

from __future__ import annotations

import time
from typing import Dict, Iterable, List, Optional, Tuple

import chess

MATE_SCORE = 100_000
MATE_MARGIN = 1_000
INF_SCORE = 1_000_000_000

PIECE_CP: Dict[chess.PieceType, int] = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 335,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

# Exact transposition table entry flags
EXACT_BOUND = 0
LOWER_BOUND = 1
UPPER_BOUND = -1


class SearchTimeoutError(Exception):
    """Raised when a search exceeds its allotted time budget."""


# Alias preserved for callers importing Timeout from this module
Timeout = SearchTimeoutError


def _relative_rank(square: int, color: chess.Color) -> int:
    rank = chess.square_rank(square)
    return rank if color == chess.WHITE else 7 - rank


def _center_proximity(square: int, color: chess.Color) -> float:
    rel_r = _relative_rank(square, color)
    file_idx = chess.square_file(square)
    return 3.5 - max(abs(file_idx - 3.5), abs(rel_r - 3.5))


def _piece_square_bonus(
    piece_type: chess.PieceType,
    square: int,
    color: chess.Color,
    is_endgame: bool,
) -> int:
    rel_r = _relative_rank(square, color)
    file_idx = chess.square_file(square)
    center = _center_proximity(square, color)

    if piece_type == chess.PAWN:
        central_bonus = 16 if (file_idx in (3, 4) and rel_r in (3, 4)) else 0
        advancement_rate = 14 if is_endgame else 5
        return int(max(0, rel_r - 1) * advancement_rate + central_bonus)

    if piece_type == chess.KNIGHT:
        return int(center * 14 - 18)

    if piece_type == chess.BISHOP:
        home_penalty = -10 if rel_r == 0 else 0
        return int(center * 8 - 6 + home_penalty)

    if piece_type == chess.ROOK:
        seventh_rank_bonus = 22 if rel_r == 6 else 0
        central_file_bonus = 6 if file_idx in (3, 4) else 0
        return seventh_rank_bonus + central_file_bonus

    if piece_type == chess.QUEEN:
        early_queen_penalty = -12 if (not is_endgame and rel_r > 2 and file_idx in (3, 4)) else 0
        return int(center * 3 + early_queen_penalty)

    if piece_type == chess.KING:
        if is_endgame:
            return int(center * 16)
        shield_file_bonus = 24 if file_idx in (0, 1, 2, 5, 6, 7) and file_idx != 3 else -15
        return int(shield_file_bonus - rel_r * 22)

    return 0


def _pawn_structure_and_passed_bonus(
    board: chess.Board,
    color: chess.Color,
    is_endgame: bool,
) -> int:
    enemy = not color
    pawns_by_file: Dict[int, List[int]] = {f: [] for f in range(8)}
    enemy_pawn_squares: List[int] = []

    for sq, piece in board.piece_map().items():
        if piece.piece_type == chess.PAWN:
            if piece.color == color:
                pawns_by_file[chess.square_file(sq)].append(chess.square_rank(sq))
            else:
                enemy_pawn_squares.append(sq)

    score = 0
    for f in range(8):
        ranks = pawns_by_file[f]
        if not ranks:
            continue

        # Doubled pawns
        if len(ranks) > 1:
            score -= 14 * (len(ranks) - 1)

        adj_files = [af for af in (f - 1, f + 1) if 0 <= af <= 7]
        has_friendly_neighbor = any(len(pawns_by_file[af]) > 0 for af in adj_files)

        for r in ranks:
            # Isolated pawn
            if not has_friendly_neighbor:
                score -= 12

            # Passed pawn check
            ahead_ranks = range(r + 1, 8) if color == chess.WHITE else range(0, r)
            blocked_ahead = any(er in ahead_ranks for er in pawns_by_file[f])
            enemy_adj_ahead = any(
                chess.square_file(esq) in adj_files and chess.square_rank(esq) in ahead_ranks
                for esq in enemy_pawn_squares
            )
            if not blocked_ahead and not enemy_adj_ahead:
                advancement = r if color == chess.WHITE else (7 - r)
                scale = 2.0 if is_endgame else 1.0
                score += int(scale * (12 + 6 * max(0, advancement - 1)))

    return score


def _king_safety_and_threats(
    board: chess.Board,
    color: chess.Color,
    is_endgame: bool,
) -> int:
    enemy = not color
    score = 0

    # King shield & enemy king-ring pressure
    king_sq = board.king(color)
    if king_sq is not None and not is_endgame:
        k_file = chess.square_file(king_sq)
        k_rank = chess.square_rank(king_sq)
        front_rank = k_rank + (1 if color == chess.WHITE else -1)
        if 0 <= front_rank <= 7:
            for df in (-1, 0, 1):
                cf = k_file + df
                if 0 <= cf <= 7:
                    shield_piece = board.piece_at(chess.square(cf, front_rank))
                    if (
                        shield_piece is not None
                        and shield_piece.color == color
                        and shield_piece.piece_type == chess.PAWN
                    ):
                        score += 10
                    else:
                        score -= 8

    enemy_king_sq = board.king(enemy)
    if enemy_king_sq is not None:
        ring_squares = chess.SquareSet(chess.BB_KING_ATTACKS[enemy_king_sq])
        attacked_ring_count = sum(1 for sq in ring_squares if board.is_attacked_by(color, sq))
        score += 6 * attacked_ring_count

    # Piece activity & threatened/undefended pieces
    for sq, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        p_val = PIECE_CP[piece.piece_type]
        attacked_by_enemy = board.attackers(enemy, sq)
        defended_by_self = board.attackers(color, sq)

        if attacked_by_enemy:
            min_enemy_att_val = min(
                PIECE_CP.get(board.piece_type_at(att_sq) or chess.PAWN, PIECE_CP[chess.PAWN])
                for att_sq in attacked_by_enemy
            )
            if not defended_by_self:
                # Hanging or undefended piece under attack
                score -= int(0.45 * p_val)
            elif min_enemy_att_val < p_val:
                # Attacked by a lower-value piece
                score -= int(0.25 * (p_val - min_enemy_att_val))
            elif len(attacked_by_enemy) > len(defended_by_self):
                score -= int(0.15 * p_val)

    return score


def _mobility_diff(board: chess.Board, color: chess.Color) -> int:
    """Lightweight mobility estimate from side-to-move perspective without mutating board."""
    enemy = not color
    our_mobility = 0
    enemy_mobility = 0

    for sq, piece in board.piece_map().items():
        if piece.piece_type == chess.KING:
            continue
        attacks = board.attacks(sq)
        if piece.color == color:
            for target_sq in attacks:
                occupant = board.piece_at(target_sq)
                if occupant is None or occupant.color != color:
                    our_mobility += 1
        elif piece.color == enemy:
            for target_sq in attacks:
                occupant = board.piece_at(target_sq)
                if occupant is None or occupant.color != enemy:
                    enemy_mobility += 1

    return 2 * (our_mobility - enemy_mobility)


def evaluate_board(board: chess.Board) -> int:
    """
    Evaluate `board` in centipawns from `board.turn`'s perspective.
    Handles terminal states directly when detectable.
    """
    if board.is_checkmate():
        return -MATE_SCORE
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.can_claim_threefold_repetition()
        or board.can_claim_fifty_moves()
    ):
        return 0

    side = board.turn
    enemy = not side
    piece_map = board.piece_map()

    non_pawn_cp = sum(
        PIECE_CP[p.piece_type]
        for p in piece_map.values()
        if p.piece_type != chess.PAWN
    )
    is_endgame = non_pawn_cp <= 2600

    material_and_pst = 0
    for sq, piece in piece_map.items():
        val = PIECE_CP[piece.piece_type] + _piece_square_bonus(
            piece.piece_type, sq, piece.color, is_endgame
        )
        if piece.color == side:
            material_and_pst += val
        else:
            material_and_pst -= val

    pawn_score = _pawn_structure_and_passed_bonus(
        board, side, is_endgame
    ) - _pawn_structure_and_passed_bonus(board, enemy, is_endgame)

    safety_and_threats = _king_safety_and_threats(
        board, side, is_endgame
    ) - _king_safety_and_threats(board, enemy, is_endgame)

    mobility = _mobility_diff(board, side)
    tempo_bonus = 10

    return material_and_pst + pawn_score + safety_and_threats + mobility + tempo_bonus


def _mate_to_stored(score: int, ply: int) -> int:
    if score > MATE_SCORE - MATE_MARGIN:
        return score + ply
    if score < -MATE_SCORE + MATE_MARGIN:
        return score - ply
    return score


def _mate_from_stored(score: int, ply: int) -> int:
    if score > MATE_SCORE - MATE_MARGIN:
        return score - ply
    if score < -MATE_SCORE + MATE_MARGIN:
        return score + ply
    return score


class SearchEngine:
    """
    Alpha-beta search engine with check-aware quiescence search,
    transposition table, and iterative deepening.
    """

    def __init__(
        self,
        seconds: float = 2.0,
        max_depth: int = 24,
        max_quiescence_depth: int = 6,
        max_tt_entries: int = 500_000,
        allow_underpromotions: bool = False,
    ) -> None:
        self.seconds = float(seconds)
        self.max_depth = int(max_depth)
        self.max_quiescence_depth = int(max_quiescence_depth)
        self.max_tt_entries = int(max_tt_entries)
        self.allow_underpromotions = bool(allow_underpromotions)

        self.last_score: int = 0
        self.last_depth_completed: int = 0
        self.nodes_searched: int = 0
        self.tt: Dict[int, Tuple[int, int, int, Optional[chess.Move]]] = {}
        self._deadline: float = 0.0

    def clear_tt(self) -> None:
        self.tt.clear()

    def _position_key(self, board: chess.Board) -> int:
        # Includes piece placement, side to move, castling rights, and en passant square
        if hasattr(board, "_transposition_key"):
            return board._transposition_key()
        return hash(board.fen())

    def _check_deadline(self) -> None:
        if time.time() > self._deadline:
            raise SearchTimeoutError()

    def _legal_root_moves(self, board: chess.Board) -> List[chess.Move]:
        if self.allow_underpromotions:
            return list(board.legal_moves)
        filtered = [m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]
        return filtered if filtered else list(board.legal_moves)

    def _order_moves(
        self,
        board: chess.Board,
        moves: Iterable[chess.Move],
        tt_move: Optional[chess.Move] = None,
    ) -> List[chess.Move]:
        def score_move(mv: chess.Move) -> int:
            if tt_move is not None and mv == tt_move:
                return 10_000_000

            pts = 0
            if board.gives_check(mv):
                pts += 5_000

            if board.is_capture(mv):
                if board.is_en_passant(mv):
                    victim_val = PIECE_CP[chess.PAWN]
                else:
                    victim = board.piece_type_at(mv.to_square)
                    victim_val = PIECE_CP.get(victim, PIECE_CP[chess.PAWN]) if victim else PIECE_CP[chess.PAWN]
                attacker = board.piece_type_at(mv.from_square)
                attacker_val = PIECE_CP.get(attacker, PIECE_CP[chess.PAWN]) if attacker else PIECE_CP[chess.PAWN]
                pts += 50_000 + 10 * victim_val - attacker_val

            if mv.promotion is not None:
                pts += 40_000 + PIECE_CP.get(mv.promotion, 0)

            if board.is_castling(mv):
                pts += 2_000

            return pts

        return sorted(moves, key=score_move, reverse=True)

    def _quiesce(
        self,
        board: chess.Board,
        alpha: int,
        beta: int,
        q_depth: int = 0,
    ) -> int:
        self._check_deadline()

        in_check = board.is_check()
        legal_moves = list(board.legal_moves)

        if not legal_moves:
            return -MATE_SCORE if in_check else 0

        if not in_check:
            stand_pat = evaluate_board(board)
            if stand_pat >= beta:
                return stand_pat
            if stand_pat > alpha:
                alpha = stand_pat
            if q_depth >= self.max_quiescence_depth:
                return stand_pat
            candidates = self._order_moves(
                board,
                [m for m in legal_moves if board.is_capture(m) or m.promotion is not None],
            )
        else:
            # When in check, stand-pat is illegal/unreliable; search all legal evasions
            if q_depth >= self.max_quiescence_depth:
                return evaluate_board(board)
            candidates = self._order_moves(board, legal_moves)

        if not candidates:
            return evaluate_board(board)

        for mv in candidates:
            board.push(mv)
            try:
                score = -self._quiesce(board, -beta, -alpha, q_depth + 1)
            finally:
                board.pop()

            if score >= beta:
                return score
            if score > alpha:
                alpha = score

        return alpha

    def _alpha_beta(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
    ) -> int:
        self._check_deadline()

        if (
            board.is_repetition(2)
            or board.can_claim_threefold_repetition()
            or board.halfmove_clock >= 100
            or board.is_insufficient_material()
        ):
            return 0

        legal_moves = list(board.legal_moves)
        in_check = board.is_check()
        if not legal_moves:
            return (-MATE_SCORE + ply) if in_check else 0

        if in_check and ply < 12:
            depth += 1

        if depth <= 0:
            return self._quiesce(board, alpha, beta, 0)

        pos_key = self._position_key(board)
        tt_move: Optional[chess.Move] = None
        cached = self.tt.get(pos_key)
        if cached is not None:
            c_depth, c_stored_score, c_flag, tt_move = cached
            if c_depth >= depth:
                c_score = _mate_from_stored(c_stored_score, ply)
                if c_flag == EXACT_BOUND:
                    return c_score
                if c_flag == LOWER_BOUND and c_score >= beta:
                    return c_score
                if c_flag == UPPER_BOUND and c_score <= alpha:
                    return c_score

        orig_alpha = alpha
        best_score = -INF_SCORE
        best_move: Optional[chess.Move] = None

        ordered = self._order_moves(board, legal_moves, tt_move)
        for mv in ordered:
            board.push(mv)
            try:
                score = -self._alpha_beta(board, depth - 1, -beta, -alpha, ply + 1)
            finally:
                board.pop()

            if score > best_score:
                best_score = score
                best_move = mv
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        if best_score >= beta:
            flag = LOWER_BOUND
        elif best_score <= orig_alpha:
            flag = UPPER_BOUND
        else:
            flag = EXACT_BOUND

        if len(self.tt) >= self.max_tt_entries and pos_key not in self.tt:
            # Trim oldest 25% rather than wiping the entire table
            trim_count = max(1, len(self.tt) // 4)
            for old_key in list(self.tt.keys())[:trim_count]:
                self.tt.pop(old_key, None)

        self.tt[pos_key] = (
            depth,
            _mate_to_stored(best_score, ply),
            flag,
            best_move,
        )
        return best_score

    def choose_move_with_score(
        self,
        board: chess.Board,
        time_limit: Optional[float] = None,
    ) -> Tuple[Optional[chess.Move], int]:
        """
        Run iterative-deepening alpha-beta search from `board` and return
        `(best_move, centipawn_score_from_side_to_move)`.
        """
        root_moves = self._legal_root_moves(board)
        if not root_moves:
            self.last_score = -MATE_SCORE if board.is_check() else 0
            self.last_depth_completed = 0
            return None, self.last_score

        ordered_root = self._order_moves(board, root_moves)
        best_move: Optional[chess.Move] = ordered_root[0]
        best_score: int = evaluate_board(board)
        completed_depth = 0
        self.nodes_searched = 0

        budget = self.seconds if time_limit is None else float(time_limit)
        self._deadline = time.time() + max(0.01, budget)

        for depth in range(1, self.max_depth + 1):
            sim_board = board.copy(stack=True)
            alpha = -INF_SCORE
            beta = INF_SCORE
            iter_best_move: Optional[chess.Move] = None
            iter_best_score = -INF_SCORE

            try:
                for mv in self._order_moves(sim_board, root_moves, best_move):
                    self._check_deadline()
                    sim_board.push(mv)
                    self.nodes_searched += 1
                    try:
                        score = -self._alpha_beta(sim_board, depth - 1, -beta, -alpha, 1)
                    finally:
                        sim_board.pop()

                    if score > iter_best_score:
                        iter_best_score = score
                        iter_best_move = mv
                    if score > alpha:
                        alpha = score
            except SearchTimeoutError:
                break

            if iter_best_move is not None and iter_best_move in root_moves:
                best_move = iter_best_move
                best_score = iter_best_score
                completed_depth = depth

            if abs(best_score) > MATE_SCORE - MATE_MARGIN:
                break

        if best_move is None or best_move not in root_moves:
            best_move = ordered_root[0]

        self.last_score = int(best_score)
        self.last_depth_completed = completed_depth
        return best_move, self.last_score

    def move(self, board: chess.Board) -> Optional[chess.Move]:
        chosen_move, _ = self.choose_move_with_score(board, time_limit=self.seconds)
        return chosen_move


class SearchPlayer(SearchEngine):
    """Backward-compatible wrapper preserving the SearchPlayer interface."""

    def __init__(self, seconds: float = 2.0, **kwargs) -> None:
        super().__init__(seconds=seconds, **kwargs)
