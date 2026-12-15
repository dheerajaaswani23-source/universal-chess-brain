from abc import ABC, abstractmethod
import numpy as np


class BaseEnvironment(ABC):
    @property
    @abstractmethod
    def state_shape(self) -> tuple:
        pass

    @property
    @abstractmethod
    def action_size(self) -> int:
        pass

    @abstractmethod
    def clone(self):
        pass

    @abstractmethod
    def get_encoded_state(self) -> np.ndarray:
        pass

    @abstractmethod
    def get_valid_actions(self) -> list[int]:
        pass

    @abstractmethod
    def step(self, action: int) -> tuple[float, bool]:
        pass
