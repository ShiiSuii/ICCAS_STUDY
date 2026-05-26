import pygame
from gtts import gTTS
import tempfile
import threading
import time

SCRIPT = {
    "apertura": "Hola. Estoy listo para conversar.",
}
temp_files = {}

def loop():
    pygame.mixer.init()
    print("[Speech] Generating audio files with gTTS...")
    for key, text in SCRIPT.items():
        print(f"Generating {key}...")
        tts = gTTS(text=text, lang="es")
        fp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        fp.close()
        print(f"Saving {key}...")
        tts.save(fp.name)
        temp_files[key] = fp.name
    print("[Speech] All audio files ready.")

t = threading.Thread(target=loop, daemon=True)
t.start()
time.sleep(10)
