
import cv2
import base64
import requests
import json
import os

def test_prompt(img_path):
    img = cv2.imread(img_path)
    small = cv2.resize(img, (336, 336))
    _, buffer = cv2.imencode('.jpg', small)
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    
    # SUPER SIMPLE PROMPT
    prompt = (
        "Is the person in the image looking at a phone? "
        "Answer ONLY with a JSON: {\"looking_at_phone\": true/false, \"confidence\": \"low/medium/high\", \"description\": \"...\"}"
    )
    
    payload = {
        "model": "llava-phi3",
        "prompt": prompt,
        "images": [img_b64],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0}
    }
    
    resp = requests.post("http://localhost:11434/api/generate", json=payload)
    print(f"Result for {img_path}: {resp.json().get('response')}")

test_prompt("logs/snapshots/snap_T1_1758_attention_detected.jpg")
test_prompt("logs/snapshots/snap_T1_897_person_detected.jpg")
