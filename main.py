from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

from algoritmos.naive_bayes import NaiveBayes
from algoritmos.arbol_decision import construir_arbol, predecir as predecir_arbol
from algoritmos.red_neuronal import RedNeuronal


app = FastAPI(title="Detector de Phishing - API")

# Permitir conexiones desde la app Flutter (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Modelo de datos de entrada (lo que envia Flutter) ---
class CorreoEntrada(BaseModel):
    texto: str
    dominio_remitente: str = ""
    dominio_enlaces: str = ""
    num_enlaces: int = 0
    tiene_adjuntos: bool = False
    num_errores_ortograficos: int = 0


# --- Variables globales para los modelos entrenados ---
modelo_nb = None
arbol = None
modelo_rn = None
CARACTERISTICAS_ARBOL = ["num_enlaces", "tiene_adjuntos", "num_errores_ortograficos", "dominio_coincide"]
CARACTERISTICAS_RN = ["num_enlaces", "tiene_adjuntos", "num_errores_ortograficos", "dominio_coincide"]


@app.on_event("startup")
def entrenar_modelos():
    """Se ejecuta una sola vez al iniciar el servidor."""
    global modelo_nb, arbol, modelo_rn

    print("Cargando dataset y entrenando modelos...")
    df = pd.read_csv("data/emails_dataset.csv")
    df["dominio_coincide"] = (df["dominio_remitente"] == df["dominio_enlaces"]).astype(int)
    df["tiene_adjuntos_int"] = df["tiene_adjuntos"].astype(int)

    # --- Naive Bayes ---
    modelo_nb = NaiveBayes()
    modelo_nb.entrenar(df["texto"].tolist(), df["es_phishing"].tolist())

    # --- Arbol de Decision ---
    datos_arbol = df[["num_enlaces", "tiene_adjuntos", "num_errores_ortograficos", "dominio_coincide"]].to_dict("records")
    etiquetas = df["es_phishing"].tolist()
    arbol = construir_arbol(datos_arbol, etiquetas, CARACTERISTICAS_ARBOL, max_profundidad=5)

    # --- Red Neuronal ---
    X = df[["num_enlaces", "tiene_adjuntos_int", "num_errores_ortograficos", "dominio_coincide"]].values.astype(float)
    y = df["es_phishing"].values.reshape(-1, 1).astype(float)
    modelo_rn = RedNeuronal(n_entradas=X.shape[1], n_ocultas=8, tasa_aprendizaje=0.5)
    modelo_rn.entrenar(X, y, epocas=1000)

    print("Modelos listos.")


@app.get("/")
def root():
    return {"mensaje": "API Detector de Phishing activa"}


@app.post("/analyze")
def analizar_correo(correo: CorreoEntrada):
    # --- Calcular caracteristica derivada ---
    dominio_coincide = int(correo.dominio_remitente.strip().lower() == correo.dominio_enlaces.strip().lower()
                            and correo.dominio_remitente.strip() != "")

    # --- 1. Naive Bayes (usa el texto) ---
    pred_nb, prob_nb = modelo_nb.predecir(correo.texto)

    # --- 2. Arbol de Decision ---
    dato_arbol = {
        "num_enlaces": correo.num_enlaces,
        "tiene_adjuntos": correo.tiene_adjuntos,
        "num_errores_ortograficos": correo.num_errores_ortograficos,
        "dominio_coincide": bool(dominio_coincide),
    }
    pred_arbol = predecir_arbol(arbol, dato_arbol)

    # --- 3. Red Neuronal ---
    X_nuevo = np.array([[
        correo.num_enlaces,
        int(correo.tiene_adjuntos),
        correo.num_errores_ortograficos,
        dominio_coincide
    ]], dtype=float)
    prob_rn = modelo_rn.predecir(X_nuevo)[0]
    pred_rn = 1 if prob_rn >= 0.5 else 0

    # --- Veredicto final (voto mayoritario) ---
    votos = [pred_nb, pred_arbol, pred_rn]
    veredicto = 1 if sum(votos) >= 2 else 0

    return {
        "naive_bayes": {
            "es_phishing": bool(pred_nb),
            "probabilidad": round(float(prob_nb), 4)
        },
        "arbol_decision": {
            "es_phishing": bool(pred_arbol)
        },
        "red_neuronal": {
            "es_phishing": bool(pred_rn),
            "probabilidad": round(float(prob_rn), 4)
        },
        "veredicto_final": {
            "es_phishing": bool(veredicto),
            "votos_phishing": sum(votos),
            "votos_total": len(votos)
        }
    }