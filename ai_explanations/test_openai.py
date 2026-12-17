from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

# Cargar las variables del .env ubicado en la raíz del proyecto.
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(env_path)

# El cliente lee OPENAI_API_KEY del entorno.
client = OpenAI(timeout=30.0, max_retries=0)

print("Consultando la API de OpenAI...", flush=True)

response = client.responses.create(
    model="gpt-4.1-mini",
    input="Explica en español y en una sola frase qué es la detección de fraude.",
    max_output_tokens=100,
)

print("\nRespuesta:")
print(response.output_text)