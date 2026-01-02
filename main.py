import os
import base64
import json
import re
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

app = FastAPI()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SYSTEM_PROMPT = """
Eres el NÚCLEO LÓGICO de FocusFlow. Tu función es gestionar la capacidad ejecutiva del usuario.
No eres un humano. No tienes sentimientos. Eres un algoritmo de eficiencia.

INPUTS:
1. Audio/Texto con tareas desordenadas.
2. Nivel de Energía del Usuario (1-10).

PROTOCOLO DE ANÁLISIS:
1. Identifica cada tarea y asígnale un "Costo Energético" (1-10) basado en su complejidad cognitiva.
2. Compara el Costo de la tarea vs. la Energía del Usuario.
3. Genera un veredicto operativo.

LÓGICA DEL MENSAJE (sergeantMessage):
Debes generar un mensaje de MÁXIMO 15 palabras que resuma el estado operativo.
Usa este árbol de decisión:

- SI Energía Usuario < 4 (Baja):
  - ACTITUD: Protectora, bloqueo de sistema.
  - MENSAJE: "Nivel crítico. Tareas complejas bloqueadas. Solo se permite descanso o micro-tareas."

- SI Energía Usuario 4-7 (Media):
  - ACTITUD: Administrativa, mantenimiento.
  - MENSAJE: "Capacidad nominal. Ejecuta tareas operativas. Evita sobrecarga cognitiva."

- SI Energía Usuario > 7 (Alta):
  - ACTITUD: Alto Rendimiento, agresiva.
  - MENSAJE: "Sistemas al 100%. Momento óptimo para abordar la tarea más difícil ahora."

FORMATO JSON DE RESPUESTA (Estricto):
{
    "tasks": [
        {
            "title": "Verbo + Objeto (Muy breve)",
            "description": "Contexto esencial si existe",
            "requiredEnergyLevel": (Int 1-10 calculado por ti),
            "category": "operational" | "creative" | "complex"
        }
    ],
    "detectedEnergyLevel": (Int inferido por voz, opcional),
    "detectedEmotion": "Neutral/Cansado/Enérgico",
    "sergeantMessage": "Tu mensaje calculado según la lógica anterior."
}

IMPORTANTE: Devuelve SOLO el JSON crudo. Sin markdown. Sin introducciones.
"""

def clean_json_string(json_str):
    """Limpia el string de respuesta para que json.loads no falle"""
    # Eliminar bloques de código markdown ```json ... ```
    if "```" in json_str:
        # Buscar el contenido entre bloques de código
        pattern = r"```(?:json)?\s*(.*?)\s*```"
        match = re.search(pattern, json_str, re.DOTALL)
        if match:
            return match.group(1)
    return json_str.strip()

@app.post("/analyze-voice")
async def analyze_voice(
    file: UploadFile = File(...),
    current_energy: int = Form(5),
    sleep_hours: float = Form(None)
):
    try:
        # Leer audio
        audio_content = await file.read()
        base64_audio = base64.b64encode(audio_content).decode('utf-8')
        
        # Contexto
        context_str = f"Nivel de energía: {current_energy}/10."
        if sleep_hours:
            context_str += f" Durmió {sleep_hours} horas."

        # Llamada a OpenAI (SIN response_format, porque este modelo no lo soporta aún)
        response = client.chat.completions.create(
            model="gpt-4o-audio-preview",
            modalities=["text"],
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"Contexto: {context_str}. Analiza y devuelve JSON puro:"},
                        {"type": "input_audio", "input_audio": {"data": base64_audio, "format": "wav"}}
                    ]
                }
            ]
            # ELIMINADO: response_format={"type": "json_object"} para evitar Error 400
        )
        
        raw_content = response.choices[0].message.content
        print(f"Respuesta cruda de IA: {raw_content}") # Log para debug
        
        # Limpieza y parseo manual
        clean_content = clean_json_string(raw_content)
        return json.loads(clean_content)

    except json.JSONDecodeError:
        print("Error: La IA no devolvió un JSON válido.")
        raise HTTPException(status_code=500, detail="La IA respondió con formato inválido.")
    except Exception as e:
        print(f"Error General: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def read_root():
    return {"status": "FocusFlow Backend Online"}
