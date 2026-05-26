import pygame
from gtts import gTTS
import os
import time

class SpeechEngine:
    """
    Generates and plays scripted audio using gTTS + pygame.

    All audio files are pre-generated at experiment start to avoid
    latency during the session. They are cached on disk to avoid
    waiting for downloads on subsequent runs.
    """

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

    def __init__(self):
        pygame.mixer.init()
        self.is_playing  = False
        self.is_paused   = False
        self.current_track: str | None = None
        self.audio_files: dict[str, str] = {}
        self.sounds: dict[str, pygame.mixer.Sound] = {}
        self.fx_channel = pygame.mixer.Channel(1)

    # ─────────────────────────── Setup ───────────────────────────────────

    def generate_all(self):
        """Pre-generate or load all script audio files."""
        os.makedirs("audio", exist_ok=True)
        print("[Speech] Checking/Generating audio files with gTTS...")
        for key, text in self.SCRIPT.items():
            path = os.path.join("audio", f"{key}.mp3")
            if not os.path.exists(path):
                print(f"[Speech] Downloading {key}.mp3...")
                try:
                    tts = gTTS(text=text, lang="es")
                    tts.save(path)
                except Exception as e:
                    print(f"[Speech] Error generating {key}: {e}")
            self.audio_files[key] = path
            
            # Load short tracks into Sound objects (except 'respuesta' which uses music stream)
            if key != "respuesta":
                try:
                    self.sounds[key] = pygame.mixer.Sound(path)
                except Exception as e:
                    print(f"[Speech] Could not load Sound for {key}: {e}")
                
        print("[Speech] All audio files ready.")

    # ─────────────────────────── Playback ────────────────────────────────

    def play(self, track_key: str):
        if track_key not in self.audio_files:
            print(f"[Speech] Track '{track_key}' not found.")
            return

        # If same track is paused, resume instead
        if self.is_paused and self.current_track == track_key:
            self.resume()
            return

        self.current_track = track_key
        self.is_playing    = True
        self.is_paused     = False
        print(f"[Speech] Playing: {track_key}")

        if track_key == "respuesta":
            if pygame.mixer.music.get_busy():
                pygame.mixer.music.stop()
            pygame.mixer.music.load(self.audio_files[track_key])
            pygame.mixer.music.play()
        else:
            if track_key in self.sounds:
                self.fx_channel.play(self.sounds[track_key])

    def pause(self):
        if self.is_playing and not self.is_paused and self.current_track == "respuesta":
            pygame.mixer.music.pause()
            self.is_paused  = True
            self.is_playing = False
            print("[Speech] Paused main track.")

    def resume(self):
        if self.is_paused and self.current_track == "respuesta":
            pygame.mixer.music.unpause()
            self.is_paused  = False
            self.is_playing = True
            print("[Speech] Resumed main track.")

    def stop(self):
        pygame.mixer.music.stop()
        self.fx_channel.stop()
        self.is_playing    = False
        self.is_paused     = False
        self.current_track = None

    # ─────────────────────────── Status ──────────────────────────────────

    def is_busy(self) -> bool:
        """True if audio is actively playing (not paused)."""
        if self.current_track == "respuesta":
            return pygame.mixer.music.get_busy() and not self.is_paused
        else:
            return self.fx_channel.get_busy()

    def check_finished(self, track_key: str) -> bool:
        """
        Returns True once when the specified track finishes playing naturally.
        Resets is_playing flag on detection.
        """
        if self.current_track != track_key:
            return False
            
        busy = False
        if track_key == "respuesta":
            busy = pygame.mixer.music.get_busy()
        else:
            busy = self.fx_channel.get_busy()
            
        if not busy and not self.is_paused and self.is_playing:
            self.is_playing = False
            return True
        return False

    def get_position_ms(self) -> int:
        """Current playback position in milliseconds (0 if not playing)."""
        if self.current_track == "respuesta":
            return max(0, pygame.mixer.music.get_pos())
        return 0

    def get_audio_state(self) -> str:
        """Returns a loggable string: 'playing:<track>', 'paused:<track>', or 'idle'."""
        if self.is_paused and self.current_track:
            return f"paused:{self.current_track}"
        if self.is_busy() and self.current_track:
            return f"playing:{self.current_track}"
        return "idle"

    # ─────────────────────────── Cleanup ─────────────────────────────────

    def cleanup(self):
        self.stop()
        print("[Speech] Audio playback stopped.")

