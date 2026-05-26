import tkinter as tk
import threading
import pygame
from gtts import gTTS
import tempfile
import time

def generate_speech():
    print("[Thread] Starting...")
    pygame.mixer.init()
    print("[Thread] Pygame mixer init done.")
    try:
        print("[Thread] Generating gTTS...")
        tts = gTTS(text="Hola mundo", lang="es")
        fp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp3")
        fp.close()
        tts.save(fp.name)
        print("[Thread] gTTS saved.")
    except Exception as e:
        print(f"[Thread] Error: {e}")
    print("[Thread] Done.")

root = tk.Tk()
t = threading.Thread(target=generate_speech, daemon=True)
t.start()
root.after(3000, root.destroy)
root.mainloop()
