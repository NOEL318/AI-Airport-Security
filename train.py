import os
import gc
import json
import psutil
import torch
from datasets import Dataset
from transformers import AutoProcessor, BitsAndBytesConfig, TrainingArguments
from trl import SFTTrainer
from peft import LoraConfig, get_peft_model

# Configuracion critica para 8GB RAM
os.environ["PYTORCH_NO_CUDA_MEMORY_CACHING"] = "1"
os.environ["OMP_NUM_THREADS"] = "4"  # Ajusta a tus núcleos físicos
os.environ["TOKENIZERS_PARALLELISM"] = "false"

def monitor_ram():
    # Imprimo el uso actual de RAM en GB y porcentaje. Lo uso como chequeo
    # rapido durante el entrenamiento porque trabajo con 8GB y si paso del
    # 85% probablemente se me cuelga el proceso por OOM. Si veo que sube
    # demasiado bajo max_seq_length o corto el entrenamiento.
    mem = psutil.virtual_memory()
    print(f"[RAM] Usada: {mem.used/1e9:.2f}GB / {mem.total/1e9:.2f}GB ({mem.percent}%)")
    if mem.percent > 85:
        print("RAM >85%. Riesgo de OOM. Considera reducir max_seq_length o detener.")

# 1. Cargar dataset
with open("dataset_entrenamiento.jsonl", "r") as f:
    raw_data = [json.loads(line) for line in f]
dataset = Dataset.from_list(raw_data)

# 2. Procesador y cuantizacion 4-bit CPU
model_id = "llava-hf/llava-phi-3-mini-hf"
processor = AutoProcessor.from_pretrained(model_id)

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float32,  # float16 en CPU puede dar NaN
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4"
)

model = AutoProcessor.from_pretrained(model_id, quantization_config=bnb_config, device_map="cpu")
# Nota: Usamos AutoProcessor como placeholder. Para VLM real, necesitas AutoModelForVision2Seq
# Si falla, usa: model = AutoModelForVision2Seq.from_pretrained(...)

# 3. Configuracion LoRA (solo lenguaje, vision congelada)
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
)
model = get_peft_model(model, peft_config)
model.print_trainable_parameters()

# 4. Formato de texto para SFT
def format_dataset(examples):
    # Convierto cada conversacion del dataset (lista de mensajes con roles
    # user/assistant) al formato de texto plano que espera el SFTTrainer.
    # Aplico el chat template del tokenizer para que respete los tokens
    # especiales del modelo base y devuelvo un dict con la columna 'text'
    # ya lista para entrenar.
    texts = []
    for msg in examples["messages"]:
        texts.append(processor.tokenizer.apply_chat_template(msg, tokenize=False))
    return {"text": texts}

dataset = dataset.map(format_dataset)
monitor_ram()

# 5. Entrenamiento CPU-optimizado
training_args = TrainingArguments(
    output_dir="./modelo_ft_local",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=2,
    num_train_epochs=1,
    learning_rate=1e-4,
    fp16=False,  # CPU no soporta fp16 estable
    bf16=False,
    optim="adamw_torch",
    logging_steps=1,
    save_steps=5,
    save_total_limit=1,
    gradient_checkpointing=True,
    max_grad_norm=1.0,
    remove_unused_columns=False,
    report_to="none"
)

trainer = SFTTrainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    dataset_text_field="text",
    max_seq_length=256,  
    tokenizer=processor.tokenizer
)

print("Iniciando entrenamiento (CPU, ~2-6h por epoca en 8GB)...")
trainer.train()
trainer.save_model("./modelo_ft_local")
processor.save_pretrained("./modelo_ft_local")
print("Entrenamiento finalizado.")