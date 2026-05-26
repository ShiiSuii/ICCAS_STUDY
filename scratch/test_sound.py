
import pygame
import time

pygame.mixer.init()
try:
    sound = pygame.mixer.Sound("audio/pausa.mp3")
    sound.play()
    print("Playing via Sound...")
    time.sleep(2)
    print("Success")
except Exception as e:
    print(f"Error: {e}")
