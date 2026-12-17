"""Alpha-beta search player for UniversalBrain."""
import time
import chess

VAL = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}
MATE = 100000


def square_bonus(pt, sq, color, endgame):
    r = chess.square_rank(sq) if color else 7 - chess.square_rank(sq)
    f = chess.square_file(sq)
    center = 3.5 - max(abs(f - 3.5), abs(r - 3.5))  # 0 (edge) .. 3 (middle)
    if pt == chess.PAWN:
        return (r - 1) * (12 if endgame else 4) + (15 if f in (3, 4) and r in (3, 4) else 0)
    if pt == chess.KNIGHT:
        return int(center * 14 - 20)
    if pt == chess.BISHOP:
        return int(center * 8 - 8) - (10 if r == 0 else 0)
    if pt == chess.ROOK:
        return 20 if r == 6 else 0
    if pt == chess.QUEEN:
        return int(center * 3)
    if endgame:
        return int(center * 15)
    return (25 if f in (1, 2, 6) else 0) - r * 20


def evaluate(b):
    """Score from the side to move's point of view (centipawns)."""
    pieces = b.piece_map()
    endgame = sum(VAL[p.piece_type] for p in pieces.values() if p.piece_type != chess.PAWN) <= 2600
    s = 0
    for sq, p in pieces.items():
        v = VAL[p.piece_type] + square_bonus(p.piece_type, sq, p.color, endgame)
        s += v if p.color == b.turn else -v
    return s


class Timeout(Exception):
    pass


class SearchPlayer:
    def __init__(self, seconds=2.0):
        self.seconds = seconds
        self.last_score = 0  # centipawns, from the mover's side
        self.tt = {}

    def order(self, b, moves, first=None):
        def key(m):
            if m == first:
                return 10**6
            k = 0
            if b.is_capture(m):
                victim = b.piece_type_at(m.to_square) or chess.PAWN
                attacker = b.piece_type_at(m.from_square) or chess.PAWN
                k += 10000 + 10 * VAL[victim] - VAL[attacker]
            if m.promotion:
                k += 9000
            return k

        return sorted(moves, key=key, reverse=True)

    def tick(self):
        if time.time() > self.deadline:
            raise Timeout

    def quiesce(self, b, alpha, beta, depth=0):
        self.tick()
        stand = evaluate(b)
        if stand >= beta or depth >= 6:
            return stand
        alpha = max(alpha, stand)
        for m in self.order(b, list(b.generate_legal_captures())):
            b.push(m)
            try:
                score = -self.quiesce(b, -beta, -alpha, depth + 1)
            finally:
                b.pop()
            if score >= beta:
                return score
            alpha = max(alpha, score)
        return alpha

    def search(self, b, depth, alpha, beta, ply):
        self.tick()
        if b.is_repetition(2) or b.halfmove_clock >= 100 or b.is_insufficient_material():
            return 0
        moves = list(b.legal_moves)
        if not moves:
            return -MATE + ply if b.is_check() else 0
        if b.is_check() and ply < 12:
            depth += 1
        if depth <= 0:
            return self.quiesce(b, alpha, beta)
        key = b._transposition_key()
        entry = self.tt.get(key)
        first = None
        if entry:
            d, score, flag, first = entry
            if d >= depth and abs(score) < MATE - 1000:
                if flag == 0 or (flag > 0 and score >= beta) or (flag < 0 and score <= alpha):
                    return score
        original_alpha, best, best_move = alpha, -10**9, None
        for m in self.order(b, moves, first):
            b.push(m)
            try:
                score = -self.search(b, depth - 1, -beta, -alpha, ply + 1)
            finally:
                b.pop()
            if score > best:
                best, best_move = score, m
            alpha = max(alpha, score)
            if alpha >= beta:
                break
        flag = 1 if best >= beta else (-1 if best <= original_alpha else 0)
        self.tt[key] = (depth, best, flag, best_move)
        return best

    def move(self, board):
        if len(self.tt) > 500000:
            self.tt.clear()
        self.deadline = time.time() + max(0.02, float(self.seconds))
        # ChessEnv can only promote to a queen, so skip under-promotions
        root = [m for m in board.legal_moves if m.promotion in (None, chess.QUEEN)]
        if not root:
            root = list(board.legal_moves)
        if not root:
            return None

        ordered_root = self.order(board, root)
        best = ordered_root[0]
        self.last_score = evaluate(board)

        for depth in range(1, 30):
            b = board.copy()  # keeps history, so repetitions are visible
            alpha, current, current_score = -10**9, None, self.last_score
            try:
                for m in self.order(b, root, best):
                    b.push(m)
                    try:
                        score = -self.search(b, depth - 1, -10**9, -alpha, 1)
                    finally:
                        b.pop()
                    if score > alpha:
                        alpha, current, current_score = score, m, score
            except Timeout:
                break

            if current is not None:
                best, self.last_score = current, current_score
            if abs(self.last_score) > MATE - 1000:
                break
        return best
