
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
    
    # ULTRA LEAN PROMPT
    prompt = (
        "Classify the participant's attention target from the robot's perspective.\n"
        "Return only JSON:\n"
        "{\n"
        '  "person_present": true/false,\n'
        '  "attention_target": "robot" or "phone" or "elsewhere" or "none",\n'
        '  "confidence": "low" or "medium" or "high",\n'
        '  "scene_summary": "string"\n'
        "}\n"
        "Rules:\n"
        '- "robot": facing camera.\n'
        '- "phone": clearly using/looking at a smartphone.\n'
        '- "elsewhere": looking away, no phone seen.\n'
        '- "none": no person.\n'
        "- Strictly NO 'phone' if no device is visible."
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
