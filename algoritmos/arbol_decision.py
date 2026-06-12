import math
from collections import Counter


class Nodo:
    """Nodo del arbol: puede ser de decision (pregunta) o hoja (clasificacion final)."""
    def __init__(self, es_hoja=False, clase=None, caracteristica=None, umbral=None,
                 rama_si=None, rama_no=None):
        self.es_hoja = es_hoja
        self.clase = clase                  # solo si es_hoja
        self.caracteristica = caracteristica  # solo si NO es hoja (ej: "num_enlaces")
        self.umbral = umbral                # solo si NO es hoja (ej: 2)
        self.rama_si = rama_si              # subarbol si caracteristica >= umbral (o == True)
        self.rama_no = rama_no              # subarbol si caracteristica < umbral (o == False)


def calcular_entropia(etiquetas):
    """Entropia de un conjunto de etiquetas (lista de 0s y 1s)."""
    total = len(etiquetas)
    if total == 0:
        return 0
    conteo = Counter(etiquetas)
    entropia = 0
    for clase in conteo:
        p = conteo[clase] / total
        entropia -= p * math.log2(p)
    return entropia


def dividir_datos(datos, etiquetas, caracteristica, umbral):
    """
    Divide los datos en dos grupos segun: dato[caracteristica] >= umbral (rama_si)
    o dato[caracteristica] < umbral (rama_no).
    Para booleanos, umbral sera True/False y se compara con ==.
    """
    si_datos, si_etiquetas = [], []
    no_datos, no_etiquetas = [], []

    for dato, etiqueta in zip(datos, etiquetas):
        valor = dato[caracteristica]
        if isinstance(umbral, bool):
            condicion = (valor == umbral)
        else:
            condicion = (valor >= umbral)

        if condicion:
            si_datos.append(dato)
            si_etiquetas.append(etiqueta)
        else:
            no_datos.append(dato)
            no_etiquetas.append(etiqueta)

    return si_datos, si_etiquetas, no_datos, no_etiquetas


def mejor_division(datos, etiquetas, caracteristicas):
    """
    Busca la (caracteristica, umbral) que maximiza la ganancia de informacion.
    Retorna: (mejor_caracteristica, mejor_umbral, mejor_ganancia)
    """
    entropia_actual = calcular_entropia(etiquetas)
    mejor_ganancia = 0
    mejor_caracteristica = None
    mejor_umbral = None

    for caracteristica in caracteristicas:
        # Obtener posibles valores/umbrales para esta caracteristica
        valores = set(dato[caracteristica] for dato in datos)

        for umbral in valores:
            _, si_etq, _, no_etq = dividir_datos(datos, etiquetas, caracteristica, umbral)

            if len(si_etq) == 0 or len(no_etq) == 0:
                continue  # division inutil, no separa nada

            total = len(etiquetas)
            entropia_ponderada = (
                (len(si_etq) / total) * calcular_entropia(si_etq) +
                (len(no_etq) / total) * calcular_entropia(no_etq)
            )
            ganancia = entropia_actual - entropia_ponderada

            if ganancia > mejor_ganancia:
                mejor_ganancia = ganancia
                mejor_caracteristica = caracteristica
                mejor_umbral = umbral

    return mejor_caracteristica, mejor_umbral, mejor_ganancia


def construir_arbol(datos, etiquetas, caracteristicas, profundidad=0, max_profundidad=5):
    # Caso base 1: todos son de la misma clase
    if len(set(etiquetas)) == 1:
        return Nodo(es_hoja=True, clase=etiquetas[0])

    # Caso base 2: profundidad maxima alcanzada o pocos datos
    if profundidad >= max_profundidad or len(etiquetas) < 5:
        clase_mayoritaria = Counter(etiquetas).most_common(1)[0][0]
        return Nodo(es_hoja=True, clase=clase_mayoritaria)

    caracteristica, umbral, ganancia = mejor_division(datos, etiquetas, caracteristicas)

    # Si ninguna division mejora, hacer hoja con clase mayoritaria
    if caracteristica is None or ganancia == 0:
        clase_mayoritaria = Counter(etiquetas).most_common(1)[0][0]
        return Nodo(es_hoja=True, clase=clase_mayoritaria)

    si_datos, si_etq, no_datos, no_etq = dividir_datos(datos, etiquetas, caracteristica, umbral)

    rama_si = construir_arbol(si_datos, si_etq, caracteristicas, profundidad + 1, max_profundidad)
    rama_no = construir_arbol(no_datos, no_etq, caracteristicas, profundidad + 1, max_profundidad)

    return Nodo(
        es_hoja=False,
        caracteristica=caracteristica,
        umbral=umbral,
        rama_si=rama_si,
        rama_no=rama_no
    )


def predecir(nodo, dato):
    """Recorre el arbol para clasificar un dato nuevo."""
    if nodo.es_hoja:
        return nodo.clase

    valor = dato[nodo.caracteristica]
    if isinstance(nodo.umbral, bool):
        condicion = (valor == nodo.umbral)
    else:
        condicion = (valor >= nodo.umbral)

    if condicion:
        return predecir(nodo.rama_si, dato)
    else:
        return predecir(nodo.rama_no, dato)


def imprimir_arbol(nodo, prefijo=""):
    """Imprime el arbol de forma legible (para entender/defender la estructura)."""
    if nodo.es_hoja:
        clase_texto = "PHISHING" if nodo.clase == 1 else "LEGITIMO"
        print(f"{prefijo}-> {clase_texto}")
        return

    if isinstance(nodo.umbral, bool):
        condicion_si = f"{nodo.caracteristica} == {nodo.umbral}"
        condicion_no = f"{nodo.caracteristica} == {not nodo.umbral}"
    else:
        condicion_si = f"{nodo.caracteristica} >= {nodo.umbral}"
        condicion_no = f"{nodo.caracteristica} < {nodo.umbral}"

    print(f"{prefijo}[{condicion_si}]")
    imprimir_arbol(nodo.rama_si, prefijo + "  ")
    print(f"{prefijo}[{condicion_no}]")
    imprimir_arbol(nodo.rama_no, prefijo + "  ")