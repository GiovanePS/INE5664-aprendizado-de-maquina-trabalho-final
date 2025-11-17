# Talvez seja uma boa tratar os modelos como classes.
# Cada modelo teria métodos como fit, predict, evaluate, etc.
# No Pytorch, é mais ou menos assim que funciona. Por exemplo: torch.nn.Sequential

class Model:
    def __init__(self, layers):
        """Initialize the model parameters, like weights and biases, layers, loss, etc."""
        # TODO: Talvez os pesos devam ser colocados aqui
        """
        layers: lista de objetos Dense.
        """
        self.layers = layers
        self.loss_fn = None
        self.loss_derivative = None
        self.lr = None
        
        
    # Define loss e otimizador
    def compile(self, loss, loss_derivative, learning_rate=0.01):
        self.loss_fn = loss
        self.loss_derivative = loss_derivative
        self.lr = learning_rate
    

    # Forward geral (todas as camadas)
    def forward(self, X):
        for layer in self.layers:
            X = layer.forward(X)
        return X
    

    # Backward geral (todas as camadas)
    def backward(self, dLoss):
        grad = dLoss
        for layer in reversed(self.layers):
            grad = layer.backward(grad)


    # Atualiza todos os pesos
    def update_weights(self):
        for layer in self.layers:
            if hasattr(layer, "update_params"):
                layer.update_params(self.lr)


    # loop de treino
    def fit(self, X, y, epochs=100, batch_size=32):
        """Train the model on the given dataset."""
        m = X.shape[0]

        for epoch in range(epochs):
            permutation = np.random.permutation(m)
            X = X[permutation]
            y = y[permutation]

            epoch_loss = 0

            # Mini-batches
            for i in range(0, m, batch_size):
                X_batch = X[i:i+batch_size]
                y_batch = y[i:i+batch_size]

                # Forward
                y_pred = self.forward(X_batch)

                # Loss
                loss = self.loss_fn(y_batch, y_pred)
                epoch_loss += loss

                # Backward
                dLoss = self.loss_derivative(y_batch, y_pred)
                self.backward(dLoss)

                # SGD update
                self.update_weights()

            print(f"Epoch {epoch+1}/{epochs} - Loss: {epoch_loss:.4f}")


    def predict(self, X: list[list[float]]) -> list[float]:
        """Make predictions using the trained model."""
        return self.forward(X)


    def evaluate(self, X: list[list[float]], y: list[float]) -> float:
        """Evaluate the model performance on the given dataset."""
        ...
