
import cv2
import base64
import requests
import json
import os

def test_prompt(img_path, prompt):
    img = cv2.imread(img_path)
    small = cv2.resize(img, (336, 336))
    _, buffer = cv2.imencode('.jpg', small)
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    
    payload = {
        "model": "llava-phi3",
        "prompt": prompt,
        "images": [img_b64],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0}
    }
    
    resp = requests.post("http://localhost:11434/api/generate", json=payload)
    print(f"Result: {resp.json().get('response')}")

img = "logs/snapshots/snap_T1_8612_person_detected.jpg"

print("--- Testing Refined Balanced Prompt ---")
prompt_balanced = (
    "You are the semantic perception module of an expressive robotic head.\n"
    "Interpret the image from the robot's egocentric perspective.\n\n"
    "Return only valid JSON with exactly these fields:\n"
    "{\n"
    '  "person_present": true or false,\n'
    '  "attention_target": "robot" or "phone" or "elsewhere" or "none",\n'
    '  "confidence": "low" or "medium" or "high",\n'
    '  "scene_summary": "one short sentence"\n'
    "}\n\n"
    "Decision rules:\n"
    '1. "robot": person is clearly facing the camera.\n'
    '2. "phone": a physical smartphone is clearly visible and being used.\n'
    '3. "elsewhere": person is visible but looking away from camera/robot and NOT using a phone.\n'
    '4. "none": no person visible.\n\n'
    "Strict: Only use 'phone' if the device is visible. If the person is looking away but no phone is seen, use 'elsewhere'."
)

test_prompt(img, prompt_balanced)
