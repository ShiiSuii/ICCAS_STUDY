import os
import cv2
import base64
import json
import requests

def main():
    # Use the distracted image
    img_path = "logs/snapshots/snap_T1_15388_user_distracted.jpg"
    img = cv2.imread(img_path)
    small_frame = cv2.resize(img, (378, 378))
    _, buffer = cv2.imencode('.jpg', small_frame)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    
    prompt = "Describe exactly what the person in the foreground is holding and where their eyes are pointing."
    
    payload = {
        "model": "llava-phi3",
        "prompt": prompt,
        "images": [img_base64],
        "stream": False
    }
    
    response = requests.post("http://localhost:11434/api/generate", json=payload)
    print(response.json().get("response"))

if __name__ == "__main__":
    main()
