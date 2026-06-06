import copy
from abc import ABC, abstractmethod
import numpy as np

# NOMENCLATURE:
# z - array of weighted sums
# p - the output of a layer (predicted value)
# o - the final output of the neural network (e.g. for a sigmoid unit in the output layer with p = 0.86, o = 1)


#######################################################################


class Activation(ABC):

    @abstractmethod
    def __call__(self, z: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def gradient(self, z: np.ndarray) -> np.ndarray:
        pass

    @abstractmethod
    def final_output(self, p: np.ndarray) -> np.ndarray:
        pass

#######################################################################


class Sigmoid(Activation):

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-z))

    def gradient(self, z: np.ndarray) -> np.ndarray:
        p = self.__call__(z)
        return p * (1 - p)

    def final_output(self, p: np.ndarray) -> np.ndarray:
        o = np.round(p)
        return o

#########################################################################


class Softmax(Activation):

    def __call__(self, z: np.ndarray) -> np.ndarray:
        e_i = np.exp(z - np.max(z, axis=-1, keepdims=True))
        return e_i / np.sum(e_i, axis=-1, keepdims=True)

    def gradient(self, z: np.ndarray) -> np.ndarray:
        p = self.__call__(z)
        return p * (1 - p)

    def final_output(self, p: np.ndarray) -> np.ndarray:
        one_positions = np.argmax(p, axis=1)
        o = np.zeros(p.shape)
        for i, one_position in enumerate(one_positions):
            o[i][one_position] = 1
        return o

#########################################################################


class Linear(Activation):

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return copy.deepcopy(z)

    def gradient(self, z: np.ndarray) -> np.ndarray:
        return np.full(z.shape, 1.0, dtype=float)

    def final_output(self, p: np.ndarray) -> np.ndarray:
        return p

#########################################################################
