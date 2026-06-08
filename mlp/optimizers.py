import numpy as np


class SGD:
    def __init__(self, learning_rate=0.01):
        self.learning_rate = learning_rate

    def update(self, params, grads):
        for key in grads:
            params[key] -= self.learning_rate * grads[key]
        return params


class SGDMomentum:
    def __init__(self, learning_rate=0.01, momentum=0.9):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self._velocity = {}

    def update(self, params, grads):
        for key in grads:
            if key not in self._velocity:
                self._velocity[key] = np.zeros_like(params[key])
            self._velocity[key] = (
                self.momentum * self._velocity[key]
                - self.learning_rate * grads[key]
            )
            params[key] += self._velocity[key]
        return params


class Adam:
    def __init__(self, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8):
        self.learning_rate = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self._m = {}
        self._v = {}
        self._t = 0

    def update(self, params, grads):
        self._t += 1
        lr_t = self.learning_rate * (
            np.sqrt(1.0 - self.beta2 ** self._t) / (1.0 - self.beta1 ** self._t)
        )
        for key in grads:
            if key not in self._m:
                self._m[key] = np.zeros_like(params[key])
                self._v[key] = np.zeros_like(params[key])
            self._m[key] = self.beta1 * self._m[key] + (1.0 - self.beta1) * grads[key]
            self._v[key] = self.beta2 * self._v[key] + (1.0 - self.beta2) * grads[key] ** 2
            params[key] -= lr_t * self._m[key] / (np.sqrt(self._v[key]) + self.epsilon)
        return params
