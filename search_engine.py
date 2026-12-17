"""Alpha-beta search engine with quiescence search, transposition table, and iterative deepening."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple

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

EXACT_BOUND = 0
LOWER_BOUND = 1
UPPER_BOUND = -1

CLAIM_KIND_NONE = "none"
CLAIM_KIND_IMMEDIATE = "immediate_claim"
CLAIM_KIND_INTENDED_MOVE = "intended_move_claim"

TTKey = Tuple[object, int]
TTEntry = Tuple[int, int, int, Optional[chess.Move]]


@dataclass(frozen=True)
class SearchDecision:
    """Explicit root decision, including optional draw-claim actions."""

    move: Optional[chess.Move]
    score: int
    is_draw_claim: bool = False
    claim_kind: str = CLAIM_KIND_NONE
    intended_move: Optional[chess.Move] = None


class SearchTimeoutError(Exception):
    """Raised when a search exceeds its allotted time budget."""


class UnresolvedCheckError(SearchTimeoutError):
    """Raised when bounded check-evasion search cannot safely resolve check."""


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
    """Symmetric positional score from ``color``'s perspective."""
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
        early_queen_penalty = (
            -12 if (not is_endgame and rel_r > 2 and file_idx in (3, 4)) else 0
        )
        return int(center * 3 + early_queen_penalty)
    if piece_type == chess.KING:
        if is_endgame:
            return int(center * 16)
        flank_bonus = 20 if file_idx != 3 else -12
        return int(flank_bonus - rel_r * 20)
    return 0


def _side_pawn_structure_score(
    board: chess.Board,
    color: chess.Color,
    is_endgame: bool,
) -> int:
    pawns_by_file: Dict[int, List[int]] = {f: [] for f in range(8)}
    enemy_pawn_squares: List[int] = []

    for sq, piece in board.piece_map().items():
        if piece.piece_type == chess.PAWN:
            if piece.color == color:
                pawns_by_file[chess.square_file(sq)].append(chess.square_rank(sq))
            else:
                enemy_pawn_squares.append(sq)

    total = 0
    for f in range(8):
        ranks = pawns_by_file[f]
        if not ranks:
            continue

        if len(ranks) > 1:
            total -= 14 * (len(ranks) - 1)

        adj_files = [af for af in (f - 1, f + 1) if 0 <= af <= 7]
        has_friendly_neighbor = any(pawns_by_file[af] for af in adj_files)

        for r in ranks:
            if not has_friendly_neighbor:
                total -= 12

            # A passed pawn has no enemy pawn ahead on its own or adjacent files.
            if color == chess.WHITE:
                blocked_by_enemy = any(
                    chess.square_file(esq) in (f - 1, f, f + 1)
                    and chess.square_rank(esq) > r
                    for esq in enemy_pawn_squares
                )
                advancement = r
            else:
                blocked_by_enemy = any(
                    chess.square_file(esq) in (f - 1, f, f + 1)
                    and chess.square_rank(esq) < r
                    for esq in enemy_pawn_squares
                )
                advancement = 7 - r

            if not blocked_by_enemy:
                scale = 2.0 if is_endgame else 1.0
                total += int(scale * (12 + 6 * max(0, advancement - 1)))

    return total


def _side_king_and_threats_score(
    board: chess.Board,
    color: chess.Color,
    is_endgame: bool,
) -> int:
    enemy = not color
    total = 0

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
                        total += 10
                    else:
                        total -= 8

    enemy_king_sq = board.king(enemy)
    if enemy_king_sq is not None:
        ring_squares = chess.SquareSet(chess.BB_KING_ATTACKS[enemy_king_sq])
        attacked_ring_count = sum(
            1 for sq in ring_squares if board.is_attacked_by(color, sq)
        )
        total += 6 * attacked_ring_count

    for sq, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        p_val = PIECE_CP[piece.piece_type]
        attacked_by_enemy = board.attackers(enemy, sq)
        defended_by_self = board.attackers(color, sq)

        if attacked_by_enemy:
            min_enemy_att_val = min(
                PIECE_CP.get(
                    board.piece_type_at(att_sq) or chess.PAWN,
                    PIECE_CP[chess.PAWN],
                )
                for att_sq in attacked_by_enemy
            )
            if not defended_by_self:
                total -= int(0.45 * p_val)
            elif min_enemy_att_val < p_val:
                total -= int(0.25 * (p_val - min_enemy_att_val))
            elif len(attacked_by_enemy) > len(defended_by_self):
                total -= int(0.15 * p_val)

    return total


def _side_activity_score(board: chess.Board, color: chess.Color) -> int:
    activity = 0
    for sq, piece in board.piece_map().items():
        if piece.color != color or piece.piece_type == chess.KING:
            continue
        for target_sq in board.attacks(sq):
            occupant = board.piece_at(target_sq)
            if occupant is None or occupant.color != color:
                activity += 1
    return 2 * activity


def _evaluate_color_term(board: chess.Board, color: chess.Color, is_endgame: bool) -> int:
    mat_pst = 0
    for sq, piece in board.piece_map().items():
        if piece.color == color:
            mat_pst += PIECE_CP[piece.piece_type] + _piece_square_bonus(
                piece.piece_type, sq, color, is_endgame
            )
    return (
        mat_pst
        + _side_pawn_structure_score(board, color, is_endgame)
        + _side_king_and_threats_score(board, color, is_endgame)
        + _side_activity_score(board, color)
    )


def evaluate_board(board: chess.Board) -> int:
    """Evaluate in centipawns from the side-to-move perspective."""
    if board.is_checkmate():
        return -MATE_SCORE
    if (
        board.is_stalemate()
        or board.is_insufficient_material()
        or board.is_fivefold_repetition()
        or board.is_seventyfive_moves()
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

    side_score = _evaluate_color_term(board, side, is_endgame)
    enemy_score = _evaluate_color_term(board, enemy, is_endgame)
    return side_score - enemy_score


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
    """Alpha-beta search with quiescence, TT, draw claims, and iterative deepening."""

    def __init__(
        self,
        seconds: float = 2.0,
        max_depth: int = 24,
        max_quiescence_depth: int = 6,
        max_check_quiescence_depth: int = 4,
        max_tt_entries: int = 500_000,
        allow_underpromotions: bool = True,
    ) -> None:
        self.seconds = float(seconds)
        self.max_depth = int(max_depth)
        self.max_quiescence_depth = int(max_quiescence_depth)
        self.max_check_quiescence_depth = int(max_check_quiescence_depth)
        self.max_tt_entries = int(max_tt_entries)
        self.allow_underpromotions = bool(allow_underpromotions)

        self.last_score: int = 0
        self.last_depth_completed: int = 0
        self.last_decision: SearchDecision = SearchDecision(move=None, score=0)
        self.nodes_searched: int = 0
        self.tt: Dict[TTKey, TTEntry] = {}
        self._deadline: float = 0.0

    def clear_tt(self) -> None:
        self.tt.clear()

    def _position_key(self, board: chess.Board) -> TTKey:
        base_key = (
            board._transposition_key()
            if hasattr(board, "_transposition_key")
            else hash(board.fen())
        )
        return (base_key, board.halfmove_clock)

    def _can_claim_draw_immediately(self, board: chess.Board) -> bool:
        if board.is_checkmate():
            return False
        return bool(board.is_repetition(3) or board.is_fifty_moves())

    def _can_claim_draw_by_intended_move(
        self, board: chess.Board, move: chess.Move
    ) -> bool:
        if board.is_checkmate() or move not in board.legal_moves:
            return False

        board.push(move)
        try:
            if board.is_checkmate():
                return False
            return bool(board.is_repetition(3) or board.is_fifty_moves())
        finally:
            board.pop()

    def _is_history_sensitive(self, board: chess.Board) -> bool:
        return (
            len(board.move_stack) > 0
            or board.halfmove_clock > 0
            or board.is_repetition(2)
            or board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves()
        )

    def _check_deadline(self) -> None:
        if time.monotonic() > self._deadline:
            raise SearchTimeoutError("Search deadline exceeded.")

    def _legal_moves_for_search(
        self, board: chess.Board, at_root: bool
    ) -> List[chess.Move]:
        moves = list(board.legal_moves)
        if at_root and not self.allow_underpromotions:
            filtered = [m for m in moves if m.promotion in (None, chess.QUEEN)]
            return filtered if filtered else moves
        return moves

    def _order_moves(
        self,
        board: chess.Board,
        moves: Iterable[chess.Move],
        tt_move: Optional[chess.Move] = None,
    ) -> List[chess.Move]:
        legal_set = set(board.legal_moves)
        valid_tt_move = (
            tt_move if (tt_move is not None and tt_move in legal_set) else None
        )

        def score_move(mv: chess.Move) -> int:
            if valid_tt_move is not None and mv == valid_tt_move:
                return 10_000_000

            pts = 0
            if board.gives_check(mv):
                pts += 5_000
            if board.is_capture(mv):
                if board.is_en_passant(mv):
                    victim_val = PIECE_CP[chess.PAWN]
                else:
                    victim = board.piece_type_at(mv.to_square)
                    victim_val = (
                        PIECE_CP.get(victim, PIECE_CP[chess.PAWN])
                        if victim
                        else PIECE_CP[chess.PAWN]
                    )
                attacker = board.piece_type_at(mv.from_square)
                attacker_val = (
                    PIECE_CP.get(attacker, PIECE_CP[chess.PAWN])
                    if attacker
                    else PIECE_CP[chess.PAWN]
                )
                pts += 50_000 + 10 * victim_val - attacker_val
            if mv.promotion is not None:
                pts += 40_000 + PIECE_CP.get(mv.promotion, 0)
            if board.is_castling(mv):
                pts += 2_000
            return pts

        return sorted(moves, key=score_move, reverse=True)

    def _quiescence_claim_moves(
        self,
        board: chess.Board,
        legal_moves: List[chess.Move],
    ) -> Set[chess.Move]:
        """Find exact intended moves that let the current player claim a draw."""
        if not (
            board.can_claim_threefold_repetition()
            or board.can_claim_fifty_moves()
        ):
            return set()

        return {
            move
            for move in legal_moves
            if self._can_claim_draw_by_intended_move(board, move)
        }

    def _quiesce(
        self,
        board: chess.Board,
        alpha: int,
        beta: int,
        q_depth: int = 0,
        check_depth: int = 0,
    ) -> int:
        self._check_deadline()
        self.nodes_searched += 1

        legal_moves = list(board.legal_moves)
        in_check = board.is_check()

        # Checkmate/stalemate before automatic draws and optional claims.
        if not legal_moves:
            return -MATE_SCORE if in_check else 0
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_fivefold_repetition()
            or board.is_seventyfive_moves()
        ):
            return 0

        immediate_claim = self._can_claim_draw_immediately(board)
        intended_claim_moves = self._quiescence_claim_moves(board, legal_moves)
        can_claim_draw = immediate_claim or bool(intended_claim_moves)

        if in_check:
            # A claim is an optional action even while in check. At the limit,
            # return the claim value if available; never statically evaluate check.
            if check_depth >= self.max_check_quiescence_depth:
                if can_claim_draw:
                    return 0
                raise UnresolvedCheckError(
                    "Bounded check-evasion limit reached while side to move is in check."
                )

            evasions = self._order_moves(board, legal_moves)
            best = 0 if can_claim_draw else -INF_SCORE
            if best >= beta:
                return best
            if best > alpha:
                alpha = best

            for mv in evasions:
                intended_claim = mv in intended_claim_moves
                board.push(mv)
                try:
                    cont_score = -self._quiesce(
                        board, -beta, -alpha, q_depth + 1, check_depth + 1
                    )
                finally:
                    board.pop()

                option_score = max(cont_score, 0) if intended_claim else cont_score
                if option_score > best:
                    best = option_score
                if option_score > alpha:
                    alpha = option_score
                if alpha >= beta:
                    return best
            return best

        stand_pat = evaluate_board(board)
        # Immediate and intended claims are optional zero-valued actions.
        best = max(stand_pat, 0) if can_claim_draw else stand_pat
        if best >= beta:
            return best
        if best > alpha:
            alpha = best
        if q_depth >= self.max_quiescence_depth:
            return best

        tactical_moves = self._order_moves(
            board,
            [m for m in legal_moves if board.is_capture(m) or m.promotion is not None],
        )
        for mv in tactical_moves:
            intended_claim = mv in intended_claim_moves
            board.push(mv)
            try:
                cont_score = -self._quiesce(board, -beta, -alpha, q_depth + 1, 0)
            finally:
                board.pop()

            option_score = max(cont_score, 0) if intended_claim else cont_score
            if option_score > best:
                best = option_score
            if option_score >= beta:
                return best
            if option_score > alpha:
                alpha = option_score

        return best

    def _alpha_beta(
        self,
        board: chess.Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
    ) -> int:
        self._check_deadline()
        self.nodes_searched += 1

        legal_moves = list(board.legal_moves)
        in_check = board.is_check()
        if not legal_moves:
            return (-MATE_SCORE + ply) if in_check else 0
        if (
            board.is_stalemate()
            or board.is_insufficient_material()
            or board.is_fivefold_repetition()
            or board.is_seventyfive_moves()
        ):
            return 0

        if in_check and ply < 12:
            depth += 1
        if depth <= 0:
            return self._quiesce(board, alpha, beta, 0, 1 if in_check else 0)

        history_sensitive = self._is_history_sensitive(board)
        pos_key = self._position_key(board)
        tt_move: Optional[chess.Move] = None
        cached = self.tt.get(pos_key)
        if cached is not None:
            c_depth, c_stored_score, c_flag, tt_move = cached
            if not history_sensitive and c_depth >= depth:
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

        if self._can_claim_draw_immediately(board):
            best_score = 0
            if best_score > alpha:
                alpha = best_score
            if alpha >= beta:
                return best_score

        ordered = self._order_moves(board, legal_moves, tt_move)
        for mv in ordered:
            intended_claim = self._can_claim_draw_by_intended_move(board, mv)
            board.push(mv)
            try:
                cont_score = -self._alpha_beta(
                    board, depth - 1, -beta, -alpha, ply + 1
                )
            finally:
                board.pop()

            option_score = max(cont_score, 0) if intended_claim else cont_score
            if option_score > best_score:
                best_score = option_score
                best_move = mv
            if best_score > alpha:
                alpha = best_score
            if alpha >= beta:
                break

        if best_score >= beta:
            flag = LOWER_BOUND
        elif best_score <= orig_alpha:
            flag = UPPER_BOUND
        else:
            flag = EXACT_BOUND

        if not history_sensitive:
            if len(self.tt) >= self.max_tt_entries and pos_key not in self.tt:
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

    def choose_decision(
        self,
        board: chess.Board,
        time_limit: Optional[float] = None,
    ) -> SearchDecision:
        """Search iteratively and return a move or an explicit draw-claim decision."""
        root_moves = self._legal_moves_for_search(board, at_root=True)
        if not root_moves:
            terminal_score = -MATE_SCORE if board.is_check() else 0
            self.last_score = terminal_score
            self.last_depth_completed = 0
            decision = SearchDecision(
                move=None,
                score=terminal_score,
                is_draw_claim=False,
                claim_kind=CLAIM_KIND_NONE,
                intended_move=None,
            )
            self.last_decision = decision
            return decision

        ordered_root = self._order_moves(board, root_moves)
        fallback_move = ordered_root[0]
        immediate_claim_available = self._can_claim_draw_immediately(board)

        completed_decision = SearchDecision(
            move=fallback_move,
            score=0 if board.is_check() else evaluate_board(board),
            is_draw_claim=False,
            claim_kind=CLAIM_KIND_NONE,
            intended_move=None,
        )
        completed_depth = 0
        self.nodes_searched = 0

        budget = self.seconds if time_limit is None else float(time_limit)
        self._deadline = time.monotonic() + max(0.01, budget)

        for depth in range(1, self.max_depth + 1):
            sim_board = board.copy(stack=True)
            initial_stack_len = len(sim_board.move_stack)
            alpha = -INF_SCORE
            beta = INF_SCORE
            iter_best_score = -INF_SCORE
            iter_decision: Optional[SearchDecision] = None
            completed_all_root_moves = True

            try:
                if immediate_claim_available:
                    claim_val = 0
                    if claim_val > iter_best_score:
                        iter_best_score = claim_val
                        iter_decision = SearchDecision(
                            move=None,
                            score=claim_val,
                            is_draw_claim=True,
                            claim_kind=CLAIM_KIND_IMMEDIATE,
                            intended_move=None,
                        )
                    if iter_best_score > alpha:
                        alpha = iter_best_score

                for mv in self._order_moves(
                    sim_board, root_moves, completed_decision.move
                ):
                    self._check_deadline()
                    intended_claim = self._can_claim_draw_by_intended_move(
                        sim_board, mv
                    )
                    sim_board.push(mv)
                    self.nodes_searched += 1
                    try:
                        cont_score = -self._alpha_beta(
                            sim_board, depth - 1, -beta, -alpha, 1
                        )
                    finally:
                        sim_board.pop()

                    if intended_claim and cont_score <= 0:
                        cand_decision = SearchDecision(
                            move=mv,
                            score=0,
                            is_draw_claim=True,
                            claim_kind=CLAIM_KIND_INTENDED_MOVE,
                            intended_move=mv,
                        )
                        cand_score = 0
                    else:
                        cand_decision = SearchDecision(
                            move=mv,
                            score=cont_score,
                            is_draw_claim=False,
                            claim_kind=CLAIM_KIND_NONE,
                            intended_move=None,
                        )
                        cand_score = cont_score

                    if cand_score > iter_best_score:
                        iter_best_score = cand_score
                        iter_decision = cand_decision
                    if iter_best_score > alpha:
                        alpha = iter_best_score
            except SearchTimeoutError:
                completed_all_root_moves = False
                while len(sim_board.move_stack) > initial_stack_len:
                    sim_board.pop()

            if completed_all_root_moves and iter_decision is not None:
                completed_decision = iter_decision
                completed_depth = depth
            if not completed_all_root_moves:
                break
            if abs(completed_decision.score) > MATE_SCORE - MATE_MARGIN:
                break

        self.last_score = int(completed_decision.score)
        self.last_depth_completed = completed_depth
        self.last_decision = completed_decision
        return completed_decision

    def move(self, board: chess.Board) -> Optional[chess.Move]:
        """Backward-compatible move interface."""
        return self.choose_decision(board, time_limit=self.seconds).move


class SearchPlayer(SearchEngine):
    """Backward-compatible wrapper preserving the SearchPlayer interface."""

    def __init__(self, seconds: float = 2.0, **kwargs) -> None:
        super().__init__(seconds=seconds, **kwargs)
