import pygame
from gtts import gTTS
import tempfile
import threading
import time

SCRIPT = {
    "apertura":     "Hola. Estoy listo para conversar.",
    "disponibilidad": "Te escucho.",
    "respuesta": (
        "La inteligencia artificial es una rama de la informática que busca crear sistemas "
        "capaces de realizar tareas que normalmente requieren inteligencia humana, "
        "como reconocer imágenes, comprender lenguaje o tomar decisiones. "
        "En otras palabras, permite que una máquina procese información y actúe de forma útil "
        "según lo que percibe."
    ),
    "pausa":        "Te espero. Cuando termines, continúo.",
    "reanudacion":  "Continúo.",
    "cierre":       "Eso es, de forma breve, la inteligencia artificial.",
    "despedida":    "Hasta luego.",
    "desengagement": "Vuelvo a descansar. Cuando quieras, podemos continuar.",
}
temp_files = {}

def loop():
    pygame.mixer.init()
    print("[Speech] Generating audio files with gTTS...")
    for key, text in SCRIPT.items():
        print(f"Generating {key}...")
        try:
            tts = gTTS(text=text, lang="es")
            fp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
            fp.close()
            tts.save(fp.name)
            temp_files[key] = fp.name
            print(f"Saved {key}")
        except Exception as e:
            print(f"Error {key}: {e}")
    print("[Speech] All audio files ready.")

t = threading.Thread(target=loop, daemon=True)
t.start()
time.sleep(30)
