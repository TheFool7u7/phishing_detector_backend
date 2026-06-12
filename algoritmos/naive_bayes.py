import math
from collections import defaultdict
from preprocesamiento import limpiar_texto


class NaiveBayes:
    def __init__(self):
        # Probabilidades a priori de cada clase
        self.prior = {}  # {0: P(legitimo), 1: P(phishing)}

        # Conteo de cada palabra por clase: {clase: {palabra: conteo}}
        self.conteo_palabras = {0: defaultdict(int), 1: defaultdict(int)}

        # Total de palabras (con repeticion) por clase
        self.total_palabras_clase = {0: 0, 1: 0}

        # Vocabulario completo (todas las palabras vistas, sin repetir)
        self.vocabulario = set()

    def entrenar(self, textos, etiquetas):
        """
        textos: lista de strings (correos crudos)
        etiquetas: lista de 0/1 (legitimo/phishing)
        """
        total_ejemplos = len(etiquetas)
        conteo_clases = {0: 0, 1: 0}

        for texto, clase in zip(textos, etiquetas):
            conteo_clases[clase] += 1
            palabras = limpiar_texto(texto)

            for palabra in palabras:
                self.conteo_palabras[clase][palabra] += 1
                self.total_palabras_clase[clase] += 1
                self.vocabulario.add(palabra)

        # Calcular priors: P(clase) = ejemplos_de_la_clase / total_ejemplos
        for clase in [0, 1]:
            self.prior[clase] = conteo_clases[clase] / total_ejemplos

        print(f"Entrenamiento completado.")
        print(f"  Vocabulario: {len(self.vocabulario)} palabras unicas")
        print(f"  P(legitimo) = {self.prior[0]:.4f}")
        print(f"  P(phishing) = {self.prior[1]:.4f}")

    def _log_prob_palabra_dado_clase(self, palabra, clase):
        """Calcula log( P(palabra | clase) ) con Laplace smoothing."""
        conteo = self.conteo_palabras[clase][palabra]  # 0 si no existe
        total = self.total_palabras_clase[clase]
        vocab_size = len(self.vocabulario)

        prob = (conteo + 1) / (total + vocab_size)
        return math.log(prob)

    def predecir(self, texto):
        """
        Retorna (clase_predicha, probabilidad_phishing)
        clase_predicha: 0 (legitimo) o 1 (phishing)
        probabilidad_phishing: valor entre 0 y 1
        """
        palabras = limpiar_texto(texto)

        # log_prob[clase] = log(P(clase)) + sum( log(P(palabra|clase)) )
        log_prob = {}
        for clase in [0, 1]:
            log_prob[clase] = math.log(self.prior[clase])
            for palabra in palabras:
                log_prob[clase] += self._log_prob_palabra_dado_clase(palabra, clase)

        # Convertir log-probabilidades de vuelta a probabilidades normalizadas
        # restamos el maximo antes de exponenciar, para evitar overflow/underflow
        max_log = max(log_prob.values())
        prob_sin_normalizar = {
            clase: math.exp(log_prob[clase] - max_log) for clase in [0, 1]
        }
        suma = sum(prob_sin_normalizar.values())
        probabilidades = {
            clase: prob_sin_normalizar[clase] / suma for clase in [0, 1]
        }

        clase_predicha = max(probabilidades, key=probabilidades.get)
        return clase_predicha, probabilidades[1]  # probabilidades[1] = prob de phishing