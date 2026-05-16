import ollama
import os
import re
import time
from typing import Dict

def clasificar_riesgo_aeropuerto(ruta_imagen: str, modelo: str = "llava-phi3:3.8b") -> Dict[str, any]:
    # Recibe la ruta de una imagen de un entorno aeroportuario y la mando al
    # modelo VLM local que tengo corriendo en Ollama. Devuelvo un diccionario
    # con la clasificacion (SEGURA / SOSPECHOSA / INDETERMINADO / ERROR),
    # el texto crudo del modelo, el modelo usado y cuanto tardo la inferencia.
    # El parametro 'modelo' lo dejo configurable por si pruebo otros VLM.
    if not os.path.exists(ruta_imagen):
        raise FileNotFoundError(f"Imagen no encontrada: {ruta_imagen}")

    prompt = """
    Analiza esta imagen de un entorno aeroportuario. 
    Indica si la persona visible representa una amenaza inminente basándote ÚNICAMENTE en objetos claramente visibles o acciones peligrosas o ARMAS.
    
    Reglas:
    - Responde SOLO en el formato exacto indicado.
    - No asumas NADA, equipaje cerrado o objetos ocultos.
    - Usa lenguaje objetivo y técnico.
    Formato de respuesta:
    CLASIFICACION: [SEGURA|SOSPECHOSA|PELIGROSA]
    RAZON: [usa solo hechos visibles]
    """

    try:
        # Opciones optimizadas para 8GB RAM y respuestas deterministas
        options = {
            "temperature": 0.1,
            "top_p": 0.8,
            "num_predict": 80,      # Limita tokens generados
            "num_ctx": 2048,        # Reduce uso de RAM del contexto
            "repeat_penalty": 1.15,
            "num_thread": 5         # Ajusta a tu núcleos CPU si no usas GPU
        }

        inicio = time.time()
        respuesta = ollama.chat(
            model=modelo,
            messages=[{"role": "user", "content": prompt, "images": [ruta_imagen]}],
            options=options,
            stream=False
        )
        tiempo = time.time() - inicio
        texto = respuesta["message"]["content"].strip()

        match = re.search(r"(SEGURA|SOSPECHOSA)", texto, re.IGNORECASE)
        clasificacion = match.group(1).upper() if match else "INDETERMINADO"

        return {
            "clasificacion": clasificacion,
            "detalle": texto,
            "modelo_usado": modelo,
            "tiempo_inferencia_seg": round(tiempo, 2)
        }

    except Exception as e:
        return {
            "clasificacion": "ERROR",
            "detalle": str(e),
            "modelo_usado": modelo,
            "tiempo_inferencia_seg": 0.0
        }

# Prueba rapida
if __name__ == "__main__":
    IMAGEN = "imagen1.jpg"
    IMAGEN2 = "imagen2.jpeg"
    IMAGEN3 = "imagen3.jpeg"
    IMAGEN4 = "imagen4.jpeg"
    IMAGEN5 = "imagen5.jpg"


if os.path.exists(IMAGEN):
    res = clasificar_riesgo_aeropuerto(IMAGEN)
    print(f"{res['clasificacion']} | \nTiempo {res['tiempo_inferencia_seg']}s")
    print(f"{res['detalle']}")

    res = clasificar_riesgo_aeropuerto(IMAGEN2)
    print(f"\n\n{res['clasificacion']} | \nTiempo {res['tiempo_inferencia_seg']}s")
    print(f"{res['detalle']}")

    res = clasificar_riesgo_aeropuerto(IMAGEN3)
    print(f"\n\n{res['clasificacion']} | \nTiempo {res['tiempo_inferencia_seg']}s")
    print(f"{res['detalle']}")

    res = clasificar_riesgo_aeropuerto(IMAGEN4)
    print(f"\n\n{res['clasificacion']} | \nTiempo {res['tiempo_inferencia_seg']}s")
    print(f"{res['detalle']}")

    res = clasificar_riesgo_aeropuerto(IMAGEN5)
    print(f"\n\n{res['clasificacion']} | \nTiempo {res['tiempo_inferencia_seg']}s")
    print(f"{res['detalle']}")

else:
    print("Coloca una imagen en esta carpeta.")