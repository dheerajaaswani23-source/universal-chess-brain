import chess
import numpy as np
from env_interface import BaseEnvironment

PIECE_CHANNELS = {
    (chess.PAWN, chess.WHITE): 0,   (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2, (chess.ROOK, chess.WHITE): 3,
    (chess.QUEEN, chess.WHITE): 4,  (chess.KING, chess.WHITE): 5,
    (chess.PAWN, chess.BLACK): 6,   (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8, (chess.ROOK, chess.BLACK): 9,
    (chess.QUEEN, chess.BLACK): 10, (chess.KING, chess.BLACK): 11,
}


class ChessEnv(BaseEnvironment):
    def __init__(self, board: chess.Board = None):
        self.board = board if board is not None else chess.Board()

    @property
    def state_shape(self) -> tuple:
        return (14, 8, 8)

    @property
    def action_size(self) -> int:
        return 4096

    def clone(self):
        return ChessEnv(self.board.copy(stack=False))

    def get_encoded_state(self) -> np.ndarray:
        state = np.zeros((14, 8, 8), dtype=np.float32)
        for sq, piece in self.board.piece_map().items():
            ch = PIECE_CHANNELS[(piece.piece_type, piece.color)]
            row, col = divmod(sq, 8)
            state[ch, row, col] = 1.0
        state[12, :, :] = 1.0 if self.board.turn == chess.WHITE else -1.0
        state[13, :, :] = min(self.board.fullmove_number / 100.0, 1.0)
        return state

    def move_to_action(self, move: chess.Move) -> int:
        return move.from_square * 64 + move.to_square

    def action_to_move(self, action: int) -> chess.Move:
        from_sq, to_sq = divmod(action, 64)
        move = chess.Move(from_sq, to_sq)
        piece = self.board.piece_at(from_sq)
        if piece and piece.piece_type == chess.PAWN and chess.square_rank(to_sq) in (0, 7):
            move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)
        return move

    def get_valid_actions(self) -> list[int]:
        return list({self.move_to_action(m) for m in self.board.legal_moves})

    def step(self, action: int) -> tuple[float, bool]:
        mover = self.board.turn
        move = self.action_to_move(action)
        self.board.push(move)

        if not self.board.is_game_over(claim_draw=True):
            return 0.0, False

        result = self.board.result(claim_draw=True)
        if result == "1-0":
            return (1.0 if mover == chess.WHITE else -1.0), True
        if result == "0-1":
            return (1.0 if mover == chess.BLACK else -1.0), True
        return 0.0, True
