import pandas as pd
from algoritmos.naive_bayes import NaiveBayes
from sklearn.model_selection import train_test_split  # SOLO para dividir datos, no para el modelo

# Cargar dataset
df = pd.read_csv("data/emails_dataset.csv")

# Dividir en entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(
    df["texto"], df["es_phishing"], test_size=0.2, random_state=42, stratify=df["es_phishing"]
)

# Entrenar
modelo = NaiveBayes()
modelo.entrenar(X_train.tolist(), y_train.tolist())

# Evaluar
correctos = 0
for texto, etiqueta_real in zip(X_test.tolist(), y_test.tolist()):
    pred, prob = modelo.predecir(texto)
    if pred == etiqueta_real:
        correctos += 1

precision = correctos / len(y_test)
print(f"\nPrecision en datos de prueba: {precision:.2%}")

# Probar con un correo nuevo escrito por ti
correo_prueba = "Estimado cliente, su cuenta sera bloqueada. Verifique su contrasena haciendo click aqui inmediatamente."
pred, prob = modelo.predecir(correo_prueba)
print(f"\nCorreo de prueba -> Clase: {'PHISHING' if pred == 1 else 'LEGITIMO'} (prob phishing: {prob:.2%})")
