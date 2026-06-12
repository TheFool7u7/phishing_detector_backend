import pandas as pd
import numpy as np
from algoritmos.red_neuronal import RedNeuronal
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/emails_dataset.csv")
df["dominio_coincide"] = (df["dominio_remitente"] == df["dominio_enlaces"]).astype(int)
df["tiene_adjuntos"] = df["tiene_adjuntos"].astype(int)

caracteristicas = ["num_enlaces", "tiene_adjuntos", "num_errores_ortograficos", "dominio_coincide"]
X = df[caracteristicas].values.astype(float)
y = df["es_phishing"].values.reshape(-1, 1).astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

modelo = RedNeuronal(n_entradas=X_train.shape[1], n_ocultas=8, tasa_aprendizaje=0.5)

print("=== Entrenando Red Neuronal ===")
modelo.entrenar(X_train, y_train, epocas=1000)

# Evaluar
predicciones_prob = modelo.predecir(X_test)
predicciones_clase = (predicciones_prob >= 0.5).astype(int)

precision = np.mean(predicciones_clase == y_test.flatten())
print(f"\nPrecision en datos de prueba: {precision:.2%}")

# Caso de prueba
caso = np.array([[4, 1, 6, 0]], dtype=float)  # muchos enlaces, adjuntos, errores, dominios distintos
prob = modelo.predecir(caso)[0]
print(f"\nCaso de prueba -> {'PHISHING' if prob >= 0.5 else 'LEGITIMO'} (prob: {prob:.2%})")