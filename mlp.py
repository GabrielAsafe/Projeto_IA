
import copy

from layers import Dense
from loss_functions import *
from optimizers import *
from performance_metrics import *

# NOMENCLATURE:
# x - array with all the samples
# y - array with the desired output for each sample in x
# p - the output of a layer (predicted value)
# o - the final output of the neural network (e.g. for a sigmoid unit in the output layer with p = 0.86, o = 1)


class MultiLayerPerceptron:

    loss_functions = {
        'mse': MSE(),
        'cross_entropy': CrossEntropy()
    }

    performance_metrics = {
        'accuracy': Accuracy()
    }

    #######################################################################

    def __init__(self, input_size: int):
        self.input_size = input_size
        self.layers = []
        self.last_layer_activation = None
        self.optimizer = None
        self.loss = None
        self.metrics = []
        self.history = {}

    #######################################################################

    def add_layer(self, layer: Dense):
        self.layers.append(layer)

    #######################################################################

    def setup(
            self, optimizer: Optimizer = GradientDescent(),
            loss: str = 'mse',
            metrics: list[str] = ['accuracy']) -> None:

        self.last_layer_activation = self.layers[-1].activation

        self.optimizer = optimizer
        for layer in self.layers:
            layer.optimizer = copy.deepcopy(optimizer)

        self.loss = self.loss_functions[loss]

        self.metrics.clear()
        self.history['loss'] = []
        self.history['loss_val'] = []
        for key in metrics:
            self.metrics.append(self.performance_metrics[key])
            self.history[key] = []
            self.history[key + '_val'] = []

    #######################################################################

    def fit(self, x: np.ndarray, y: np.ndarray, x_val: np.ndarray = None, y_val: np.ndarray = None,
            batch_size: int = None, epochs: int = 100, learning_rate: float = 0.01, seed: int = 1) -> None:

        self.initialize(seed)
        x_batches, y_batches = self.prepare_batches(x, y, batch_size)

        for i in range(epochs):
            p_list = []
            for x_batch, y_batch in zip(x_batches, y_batches):

                p_batch = self.forward_pass(x_batch)
                self.backward_pass(y_batch)

                # updating weights
                for layer in self.layers:
                    layer.optimizer(learning_rate)

                for sample_prediction in p_batch:
                    p_list.append(sample_prediction)

            self.process_metrics(i, epochs, y, np.array(p_list), x_val, y_val)

    #######################################################################

    def initialize(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        previous_layer_size = self.input_size
        for layer in self.layers:
            layer.initialize(previous_layer_size, rng)
            previous_layer_size = layer.size

    #######################################################################

    def prepare_batches(self, x: np.ndarray, y: np.ndarray, batch_size: int) -> (list, list):
        x_batches = []
        y_batches = []
        num_of_full_batches = x.shape[0] // batch_size
        batch_begin = 0
        batch_end = batch_size
        for i in range(num_of_full_batches):
            x_batches.append(x[batch_begin: batch_end])
            y_batches.append(y[batch_begin: batch_end])
            batch_begin += batch_size
            batch_end += batch_size
        if x.shape[0] % batch_size != 0:
            x_batches.append(x[batch_begin:])
            y_batches.append(y[batch_begin:])

        return x_batches, y_batches

    #######################################################################

    def forward_pass(self, x: np.ndarray) -> np.ndarray:
        previous_p = x
        for layer in self.layers:
            previous_p = layer.forward_pass(previous_p)
        return previous_p

    #######################################################################

    # Backpropagation
    def backward_pass(self, y: np.ndarray) -> None:
        # computing errors
        self.layers[-1].compute_output_layer_errors(y, self.loss)
        next_layer = self.layers[-1]
        for layer in reversed(self.layers[:-1]):
            layer.compute_hidden_layer_errors(next_layer)
            next_layer = layer

    ######################################################################

    def predict(self, x: np.ndarray) -> np.ndarray:
        p = self.forward_pass(x)
        o = self.last_layer_activation.final_output(p)
        return o

    ######################################################################

    def evaluate(self, x: np.ndarray, y: np.ndarray) -> None:
        o = self.predict(x)
        for metric in self.metrics:
            metric_value = metric(y, o)
            print("%s: %f \t" % (metric.name, metric_value), end=' ')
        print()

    ######################################################################

    def process_metrics(self, iteration: int, num_iterations: int,
                        y: np.ndarray, p: np.ndarray, x_val: np.ndarray, y_val: np.ndarray) -> None:
        total_loss = self.loss.total_loss(y, p)
        self.history['loss'].append(total_loss)

        o = self.last_layer_activation.final_output(p)
        for metric in self.metrics:
            metric_value = metric(y, o)
            self.history[metric.name].append(metric_value)
            print("%d/%d\t %s: %f \t" % (iteration, num_iterations, metric.name, metric_value), end=' ')
        print()

        if x_val is not None and y_val is not None:
            p_val = self.forward_pass(x_val)
            total_loss = self.loss.total_loss(y_val, p_val)
            self.history['loss_val'].append(total_loss)

            o_val = self.last_layer_activation.final_output(p_val)
            for metric in self.metrics:
                metric_value = metric(y_val, o_val)
                self.history[metric.name + '_val'].append(metric_value)

    ######################################################################
