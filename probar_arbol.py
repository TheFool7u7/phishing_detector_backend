import pandas as pd
from algoritmos.arbol_decision import construir_arbol, predecir, imprimir_arbol
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/emails_dataset.csv")

# Crear caracteristica derivada: dominios coinciden?
df["dominio_coincide"] = df["dominio_remitente"] == df["dominio_enlaces"]

# Convertir filas a diccionarios (formato que espera nuestro arbol)
caracteristicas = ["num_enlaces", "tiene_adjuntos", "num_errores_ortograficos", "dominio_coincide"]
datos = df[caracteristicas].to_dict("records")
etiquetas = df["es_phishing"].tolist()

# Dividir train/test
datos_train, datos_test, etq_train, etq_test = train_test_split(
    datos, etiquetas, test_size=0.2, random_state=42, stratify=etiquetas
)

# Entrenar (construir el arbol)
arbol = construir_arbol(datos_train, etq_train, caracteristicas, max_profundidad=5)

print("=== Estructura del Arbol ===")
imprimir_arbol(arbol)

# Evaluar
correctos = sum(
    1 for dato, etq_real in zip(datos_test, etq_test)
    if predecir(arbol, dato) == etq_real
)
precision = correctos / len(etq_test)
print(f"\nPrecision en datos de prueba: {precision:.2%}")

# Probar con un caso nuevo
caso_prueba = {
    "num_enlaces": 4,
    "tiene_adjuntos": True,
    "num_errores_ortograficos": 6,
    "dominio_coincide": False
}
pred = predecir(arbol, caso_prueba)
print(f"\nCaso de prueba -> {'PHISHING' if pred == 1 else 'LEGITIMO'}")