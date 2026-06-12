import numpy as np


def sigmoid(x):
    # Clip para evitar overflow en exp() con numeros muy negativos/positivos
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def sigmoid_derivada(a):
    """Derivada de sigmoid, expresada en terminos de la SALIDA a = sigmoid(x)."""
    return a * (1 - a)


class RedNeuronal:
    def __init__(self, n_entradas, n_ocultas=8, tasa_aprendizaje=0.1, semilla=42):
        rng = np.random.default_rng(semilla)

        # Inicializacion de pesos (valores pequenos aleatorios)
        self.W1 = rng.normal(0, 1, (n_entradas, n_ocultas)) * 0.5
        self.b1 = np.zeros((1, n_ocultas))

        self.W2 = rng.normal(0, 1, (n_ocultas, 1)) * 0.5
        self.b2 = np.zeros((1, 1))

        self.tasa_aprendizaje = tasa_aprendizaje

        # Guardamos min/max de cada columna para normalizar despues
        self.min_vals = None
        self.max_vals = None

    def _normalizar(self, X, ajustar=False):
        """
        Escala las caracteristicas a rango [0, 1].
        Si ajustar=True, calcula y guarda los min/max (solo en entrenamiento).
        """
        if ajustar:
            self.min_vals = X.min(axis=0)
            self.max_vals = X.max(axis=0)

        rango = self.max_vals - self.min_vals
        rango[rango == 0] = 1  # evitar division por cero si una columna es constante

        return (X - self.min_vals) / rango

    def _forward(self, X):
        z1 = X @ self.W1 + self.b1
        a1 = sigmoid(z1)

        z2 = a1 @ self.W2 + self.b2
        a2 = sigmoid(z2)

        return a1, a2

    def entrenar(self, X, y, epocas=1000):
        """
        X: numpy array de forma (n_ejemplos, n_entradas)
        y: numpy array de forma (n_ejemplos, 1), valores 0 o 1
        """
        X = self._normalizar(X, ajustar=True)
        n = X.shape[0]

        for epoca in range(epocas):
            # --- Forward pass ---
            a1, a2 = self._forward(X)

            # --- Backward pass ---
            error_salida = a2 - y                              # (n, 1)
            delta2 = error_salida * sigmoid_derivada(a2)        # (n, 1)

            delta1 = (delta2 @ self.W2.T) * sigmoid_derivada(a1)  # (n, n_ocultas)

            # --- Gradientes ---
            grad_W2 = a1.T @ delta2 / n
            grad_b2 = np.sum(delta2, axis=0, keepdims=True) / n

            grad_W1 = X.T @ delta1 / n
            grad_b1 = np.sum(delta1, axis=0, keepdims=True) / n

            # --- Actualizar pesos (descenso de gradiente) ---
            self.W2 -= self.tasa_aprendizaje * grad_W2
            self.b2 -= self.tasa_aprendizaje * grad_b2
            self.W1 -= self.tasa_aprendizaje * grad_W1
            self.b1 -= self.tasa_aprendizaje * grad_b1

            # Imprimir progreso cada 200 epocas
            if epoca % 200 == 0 or epoca == epocas - 1:
                error_promedio = np.mean(error_salida ** 2)
                print(f"  Epoca {epoca}: error promedio = {error_promedio:.4f}")

    def predecir(self, X):
        """
        Retorna array de probabilidades de phishing (entre 0 y 1) para cada fila de X.
        """
        X = self._normalizar(X, ajustar=False)
        _, a2 = self._forward(X)
        return a2.flatten()