# Talvez seja uma boa tratar os modelos como classes.
# Cada modelo teria métodos como fit, predict, evaluate, etc.
# No Pytorch, é mais ou menos assim que funciona. Por exemplo: torch.nn.Sequential

class ModelPerceptronMultilayer:
    def __init__(self):
        """Initialize the model parameters, like weights and biases, layers, loss, etc."""
        # TODO: Talvez os pesos devam ser colocados aqui
        ...

    def fit(self, X: list[list[float]], y: list[float], epochs: int = 100, learning_rate: float = 0.01):
        """Train the model on the given dataset."""
        ...

    def predict(self, X: list[list[float]]) -> list[float]:
        """Make predictions using the trained model."""
        ...

    def evaluate(self, X: list[list[float]], y: list[float]) -> float:
        """Evaluate the model performance on the given dataset."""
        ...
