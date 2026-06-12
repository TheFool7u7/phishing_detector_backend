import re
import unicodedata

# Lista básica de stopwords en español (palabras muy comunes sin valor discriminativo)
STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al",
    "y", "o", "que", "en", "su", "sus", "se", "no", "es", "para", "por",
    "con", "le", "lo", "este", "esta", "estos", "estas", "si", "a", "como",
    "mas", "muy", "ha", "han", "fue", "ser", "esta", "estan"
}

def quitar_tildes(texto):
    """Convierte 'contraseña' -> 'contrasena', 'acción' -> 'accion'."""
    texto_normalizado = unicodedata.normalize('NFD', texto)
    return ''.join(c for c in texto_normalizado if unicodedata.category(c) != 'Mn')

def limpiar_texto(texto):
    """
    Convierte el texto crudo en una lista de palabras limpias (tokens).
    Pasos: minusculas -> quitar tildes -> quitar puntuacion/numeros -> tokenizar -> quitar stopwords
    """
    texto = texto.lower()
    texto = quitar_tildes(texto)
    # Quita todo lo que no sea letra o espacio
    texto = re.sub(r'[^a-z\s]', ' ', texto)
    # Separa en palabras, quitando espacios extra
    palabras = texto.split()
    # Quita stopwords y palabras muy cortas (1 letra)
    palabras = [p for p in palabras if p not in STOPWORDS and len(p) > 1]
    return palabras


# --- Prueba rapida ---
if __name__ == "__main__":
    ejemplo = "Verifique su contraseña INMEDIATAMENTE, su cuenta sera suspendida en 48 horas!"
    print("Original:", ejemplo)
    print("Tokens:", limpiar_texto(ejemplo))