
from activation_functions import *


class Layer(ABC):

    def __init__(self, size):
        self.size = size
        self.x = None  # layer input
        self.y = None  # layer output
        self.W = None  # layer weights matrix, also called kernel
        self.b = None  # bias array
        self.weighted_sum = None
        self.errors = None

    @abstractmethod
    def initialize(self, input_size: int, rng: np.random.Generator):
        pass

    #######################################################################

    @abstractmethod
    def forward_pass(self, x):
        pass
    #######################################################################


class Dense(Layer):
    # NOMENCLATURE:
    # x - array with all the samples
    # y - array with the desired output for each sample in x

    activation_functions = {
        'linear': Linear(),
        'sigmoid': Sigmoid(),
        'softmax': Softmax()
    }

    #######################################################################

    def __init__(self, size: int, activation: str = 'linear'):
        super().__init__(size)
        self.activation = self.activation_functions[activation]
        self.optimizer = None

    #######################################################################

    def initialize(self, input_size: int, rng: np.random.Generator):
        # So called Xavier or Glorot initialization
        limit = np.sqrt(6 / (input_size + self.size))
        self.W = rng.uniform(-limit, limit, (input_size, self.size))

        self.b = np.zeros((1, self.size))
        self.optimizer.initialize(self)

    #######################################################################

    def forward_pass(self, x):
        self.x = x
        self.weighted_sum = np.dot(x, self.W) + self.b
        self.y = self.activation(self.weighted_sum)
        return self.y

    #######################################################################

    # y - array with the desired output
    def compute_output_layer_errors(self, y, loss):
        self.errors = loss.gradient(y, self.y) * self.activation.gradient(self.weighted_sum)

    #######################################################################

    def compute_hidden_layer_errors(self, next_layer):
        self.errors = self.activation.gradient(self.weighted_sum) * np.dot(next_layer.errors, next_layer.W.T)

    #######################################################################
