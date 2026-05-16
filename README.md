# AI-Aeropuertos

Sistema de clasificacion de riesgo en entornos aeroportuarios basado en
imagenes de camaras de seguridad. Usa un modelo VLM (Vision Language Model)
local para evaluar si una escena es SEGURA o SOSPECHOSA en funcion de los
objetos y conductas visibles.

El proyecto esta pensado para correr en hardware limitado (8 GB de RAM,
CPU sin GPU dedicada) y cubre tanto la inferencia como un pipeline de
fine-tuning con LoRA y cuantizacion en 4 bits.

## Arquitectura

El repositorio se divide en dos flujos independientes:

- **Inferencia** (`main.py`): consulta a un modelo VLM servido por Ollama
  (por defecto `llava-phi3:3.8b`) pasando una imagen y un prompt
  estructurado. La respuesta se parsea con expresiones regulares para
  extraer la clasificacion final.
- **Entrenamiento** (`train.py`): carga `llava-hf/llava-phi-3-mini-hf`,
  aplica cuantizacion 4-bit (BitsAndBytes, NF4 + double quant) y entrena
  un adaptador LoRA solo sobre los modulos de lenguaje, manteniendo la
  parte de vision congelada.

## Requisitos

- Python 3.10 o superior.
- [Ollama](https://ollama.com/) instalado y corriendo localmente con el
  modelo `llava-phi3:3.8b` descargado:
  ```
  ollama pull llava-phi3:3.8b
  ```
- Dependencias de Python:
  ```
  pip install ollama psutil torch transformers datasets trl peft bitsandbytes
  ```

## Estructura del repositorio

```
.
├── main.py                      Inferencia con Ollama
├── train.py                     Fine-tuning LoRA en CPU
├── dataset_entrenamiento.jsonl  Dataset de ejemplo en formato chat
├── imagen1.jpg ... imagen5.jpg  Imagenes de prueba
└── new.txt                      Notas internas
```

## Uso

### Inferencia

Coloca una imagen en la raiz del repo (por defecto `imagen1.jpg`) y
ejecuta:

```
python main.py
```

El script imprime para cada imagen:

- `CLASIFICACION`: `SEGURA`, `SOSPECHOSA`, `INDETERMINADO` o `ERROR`.
- `Tiempo`: tiempo de inferencia en segundos.
- `RAZON`: justificacion textual generada por el modelo.

La funcion principal `clasificar_riesgo_aeropuerto(ruta_imagen, modelo)`
puede importarse desde otros modulos:

```python
from main import clasificar_riesgo_aeropuerto

resultado = clasificar_riesgo_aeropuerto("imagen1.jpg")
print(resultado["clasificacion"], resultado["detalle"])
```

### Prompt y formato de salida

El prompt fuerza al modelo a:

- Basarse unicamente en objetos o conductas claramente visibles.
- No asumir el contenido de equipaje cerrado.
- Responder con el formato fijo:
  ```
  CLASIFICACION: [SEGURA|SOSPECHOSA|PELIGROSA]
  RAZON: [hechos visibles]
  ```

### Parametros de Ollama

Las opciones en `main.py` estan ajustadas para 8 GB de RAM y respuestas
deterministas:

| Opcion           | Valor | Motivo                                       |
| ---------------- | ----- | -------------------------------------------- |
| `temperature`    | 0.1   | Reduce variabilidad de las clasificaciones   |
| `top_p`          | 0.8   | Limita el sampling a tokens probables        |
| `num_predict`    | 80    | Corta respuestas largas e innecesarias       |
| `num_ctx`        | 2048  | Limita el uso de RAM del contexto            |
| `repeat_penalty` | 1.15  | Evita repeticiones del modelo                |
| `num_thread`     | 5     | Ajustar al numero de nucleos fisicos de CPU  |

### Entrenamiento

El script `train.py` realiza fine-tuning supervisado con LoRA:

```
python train.py
```

Pasos del pipeline:

1. Carga el dataset desde `dataset_entrenamiento.jsonl`.
2. Inicializa el procesador del modelo base y la configuracion de
   cuantizacion 4-bit (NF4 + double quant, compute dtype `float32` para
   CPU).
3. Aplica un adaptador LoRA (`r=8`, `alpha=16`, `dropout=0.05`) sobre los
   modulos de atencion y MLP del bloque de lenguaje.
4. Convierte cada ejemplo del dataset a texto via el chat template del
   tokenizer.
5. Entrena con `SFTTrainer` (batch size 1, gradient accumulation 2,
   gradient checkpointing activado, `adamw_torch`, `fp16`/`bf16`
   desactivados para CPU).
6. Guarda el adaptador entrenado y el procesador en `./modelo_ft_local`.

> Nota: el entrenamiento en CPU con 8 GB de RAM puede tardar entre 2 y 6
> horas por epoca. El script imprime el uso de RAM con `monitor_ram()` y
> avisa cuando se supera el 85 %.

### Formato del dataset

`dataset_entrenamiento.jsonl` tiene una conversacion por linea en el
formato esperado por SFTTrainer:

```json
{
  "messages": [
    {
      "role": "user",
      "content": "Analiza esta imagen...",
      "images": ["data/airport/segura_001.jpg"]
    },
    {
      "role": "assistant",
      "content": "CLASIFICACION: SEGURA\nRAZON: ..."
    }
  ]
}
```

Las rutas de las imagenes son relativas al directorio de trabajo desde
donde se ejecuta el entrenamiento.

## Variables de entorno

`train.py` fija tres variables para estabilizar el entrenamiento en CPU:

- `PYTORCH_NO_CUDA_MEMORY_CACHING=1`: desactiva la cache de CUDA (no se
  usa GPU, pero evita reservas innecesarias).
- `OMP_NUM_THREADS=4`: limita los hilos de OpenMP a los nucleos fisicos.
- `TOKENIZERS_PARALLELISM=false`: evita warnings y deadlocks del
  tokenizer al usar workers.

## Limitaciones conocidas

- El parseo de la respuesta del modelo solo reconoce `SEGURA` y
  `SOSPECHOSA`; otras clasificaciones (por ejemplo `PELIGROSA`) caen como
  `INDETERMINADO`.
- El dataset incluido es solo un ejemplo minimo (5 entradas). Para un
  fine-tuning util se necesita un dataset mucho mas grande y
  balanceado.
- `train.py` carga el modelo via `AutoProcessor` como placeholder; para
  un VLM real puede ser necesario `AutoModelForVision2Seq` u otra clase
  especifica del modelo.
- Todo el procesamiento es local: no se envian imagenes a servicios
  externos.

## Licencia

Uso interno / experimental. Definir licencia antes de publicar.
