import numpy as np
from mlp.activations import ACTIVATIONS, softmax
from mlp.losses import cross_entropy_loss, cross_entropy_gradient


class MLP:
    """
    Multi-Layer Perceptron with configurable depth, activations, and optimizer.

    Parameters
    ----------
    layer_sizes : list[int]
        Sizes of every layer including input and output.
        Example: [784, 256, 128, 10]
    activations : list[str]
        One activation name per hidden layer ('relu', 'sigmoid', 'tanh').
        len(activations) == len(layer_sizes) - 2
    optimizer : SGD | SGDMomentum | Adam
        Optimizer instance used to update parameters.
    """

    def __init__(self, layer_sizes, activations, optimizer):
        if len(activations) != len(layer_sizes) - 2:
            raise ValueError(
                f"Expected {len(layer_sizes) - 2} activations, got {len(activations)}."
            )
        self.layer_sizes = layer_sizes
        self.activations = activations
        self.optimizer = optimizer
        self.params = {}
        self._cache = {}
        self._init_weights()

    # ------------------------------------------------------------------
    # Weight initialisation
    # ------------------------------------------------------------------

    def _init_weights(self):
        n_layers = len(self.layer_sizes)
        for l in range(1, n_layers):
            n_in = self.layer_sizes[l - 1]
            n_out = self.layer_sizes[l]
            is_hidden = l < n_layers - 1
            act_name = self.activations[l - 1] if is_hidden else None

            # He init for ReLU; Xavier for tanh / sigmoid / output
            if is_hidden and act_name == "relu":
                scale = np.sqrt(2.0 / n_in)
            else:
                scale = np.sqrt(2.0 / (n_in + n_out))

            self.params[f"W{l}"] = np.random.randn(n_out, n_in) * scale
            self.params[f"b{l}"] = np.zeros((n_out, 1))

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def forward(self, X):
        """
        X : (n_features, batch_size)
        Returns probabilities (n_classes, batch_size).
        """
        self._cache["A0"] = X
        n_layers = len(self.layer_sizes)
        A = X

        for l in range(1, n_layers - 1):
            Z = self.params[f"W{l}"] @ A + self.params[f"b{l}"]
            act_fn, _ = ACTIVATIONS[self.activations[l - 1]]
            A = act_fn(Z)
            self._cache[f"Z{l}"] = Z
            self._cache[f"A{l}"] = A

        # Output layer — softmax
        L = n_layers - 1
        Z = self.params[f"W{L}"] @ A + self.params[f"b{L}"]
        A = softmax(Z)
        self._cache[f"Z{L}"] = Z
        self._cache[f"A{L}"] = A
        return A

    # ------------------------------------------------------------------
    # Backward pass
    # ------------------------------------------------------------------

    def backward(self, y_true):
        """
        y_true : (n_classes, batch_size) — one-hot
        Returns dict of gradients with the same keys as self.params.
        """
        grads = {}
        n_layers = len(self.layer_sizes)
        L = n_layers - 1

        # Combined gradient: dL/dZ_L = (softmax - y) / m
        dZ = cross_entropy_gradient(self._cache[f"A{L}"], y_true)

        for l in range(L, 0, -1):
            A_prev = self._cache[f"A{l - 1}"]
            grads[f"W{l}"] = dZ @ A_prev.T
            grads[f"b{l}"] = np.sum(dZ, axis=1, keepdims=True)

            if l > 1:
                dA = self.params[f"W{l}"].T @ dZ
                _, act_deriv = ACTIVATIONS[self.activations[l - 2]]
                dZ = dA * act_deriv(self._cache[f"Z{l - 1}"])

        return grads

    # ------------------------------------------------------------------
    # Training helpers
    # ------------------------------------------------------------------

    def _one_hot(self, y, n_classes):
        m = y.shape[0]
        oh = np.zeros((n_classes, m))
        oh[y, np.arange(m)] = 1.0
        return oh

    def train_step(self, X_batch, y_batch_oh):
        y_pred = self.forward(X_batch)
        loss = cross_entropy_loss(y_pred, y_batch_oh)
        grads = self.backward(y_batch_oh)
        self.params = self.optimizer.update(self.params, grads)
        return loss

    def fit(
        self,
        X_train,
        y_train,
        X_val=None,
        y_val=None,
        epochs=20,
        batch_size=128,
        verbose=True,
    ):
        """
        X_train : (n_features, n_samples)
        y_train : (n_samples,) integer labels
        """
        n_samples = X_train.shape[1]
        n_classes = self.layer_sizes[-1]
        history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}

        for epoch in range(1, epochs + 1):
            idx = np.random.permutation(n_samples)
            X_shuf = X_train[:, idx]
            y_shuf = y_train[idx]

            epoch_loss, n_batches = 0.0, 0
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                X_b = X_shuf[:, start:end]
                y_b = self._one_hot(y_shuf[start:end], n_classes)
                epoch_loss += self.train_step(X_b, y_b)
                n_batches += 1

            train_loss = epoch_loss / n_batches
            train_acc = self.accuracy(X_train, y_train)
            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)

            msg = f"Epoch {epoch:3d}/{epochs}  loss={train_loss:.4f}  acc={train_acc:.4f}"

            if X_val is not None:
                val_pred = self.forward(X_val)
                val_oh = self._one_hot(y_val, n_classes)
                val_loss = cross_entropy_loss(val_pred, val_oh)
                val_acc = self.accuracy(X_val, y_val)
                history["val_loss"].append(val_loss)
                history["val_acc"].append(val_acc)
                msg += f"  val_loss={val_loss:.4f}  val_acc={val_acc:.4f}"

            if verbose:
                print(msg)

        return history

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, X):
        """Returns integer class predictions."""
        return np.argmax(self.forward(X), axis=0)

    def accuracy(self, X, y):
        return float(np.mean(self.predict(X) == y))
