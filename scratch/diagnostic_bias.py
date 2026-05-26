
import cv2
import base64
import requests
import json
import os

def test_frame(img_path):
    if not os.path.exists(img_path):
        print(f"File {img_path} not found")
        return
        
    img = cv2.imread(img_path)
    small = cv2.resize(img, (336, 336))
    _, buffer = cv2.imencode('.jpg', small)
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    
    # Current project prompt
    prompt = (
        "You are the semantic perception module of an expressive robotic head used in a human-robot interaction study.\n\n"
        "The image is captured from a camera mounted on the robot's head. Interpret the image from the robot's egocentric perspective.\n\n"
        "Your task is only to classify the participant's apparent attention target.\n"
        "Return only valid JSON with exactly these fields:\n"
        "{\n"
        '  "person_present": true or false,\n'
        '  "attention_target": "robot" or "phone" or "elsewhere" or "none",\n'
        '  "confidence": "low" or "medium" or "high",\n'
        '  "scene_summary": "one short sentence"\n'
        "}\n\n"
        "Decision rules:\n"
        '- Use "robot" only if a person is visible and clearly oriented toward the robot/camera.\n'
        '- Use "phone" if a person is visible and appears to be looking at or using a smartphone.\n'
        '- Use "elsewhere" if a person is visible but looking away from the robot and not clearly at a phone.\n'
        '- Use "none" if no person is visible.\n'
        '- Be strict: only classify as "phone" if a smartphone is clearly visible and in use.\n'
        '- If the person is not facing the robot/camera, do not classify as "robot".\n'
        '- Do not infer emotions.\n'
        '- Do not output any text outside the JSON.'
    )
    
    payload = {
        "model": "llava-phi3",
        "prompt": prompt,
        "images": [img_b64],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0}
    }
    
    print(f"Testing {img_path}...")
    resp = requests.post("http://localhost:11434/api/generate", json=payload)
    print(resp.json().get("response"))

test_frame("logs/snapshots/snap_T1_8612_person_detected.jpg")
