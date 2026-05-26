import os
import cv2
import base64
import json
import requests
import time
import pandas as pd

def get_vlm_prompt(state):
    return (
        "You are the semantic perception module of an expressive robotic head used in a human-robot interaction study.\n\n"
        "The image is captured from a camera mounted on the robot's head. Interpret the image from the robot's egocentric perspective.\n\n"
        f"Current robot state: {state}\n"
        "Condition: B\n"
        "Scenario: 2\n\n"
        "Your task is only to classify the participant's apparent attention target.\n"
        "You do not control the robot.\n\n"
        "Return only valid JSON with exactly these fields:\n"
        "{\n"
        f'  "robot_state": "{state}",\n'
        '  "person_present": true or false,\n'
        '  "attention_target": "robot" or "phone" or "elsewhere" or "none" or "unknown",\n'
        '  "interaction_availability": "high" or "medium" or "low",\n'
        '  "visible_objects": [],\n'
        '  "scene_summary": "one short sentence",\n'
        '  "confidence": "low" or "medium" or "high"\n'
        "}\n\n"
        "Decision rules:\n"
        '- Use "robot" only if the person\'s face or gaze is clearly oriented toward the robot/camera.\n'
        '- Use "phone" if a smartphone is visible and the person appears to be looking at it or using it.\n'
        '- Use "elsewhere" if the person is visible but looking away from the robot and not clearly at a phone.\n'
        '- Use "none" if no person is visible.\n'
        '- Use "unknown" if the image is unclear, cropped, ambiguous, or the attention target cannot be determined.\n'
        '- If a phone is visible near the person\'s gaze direction, prefer "phone" over "robot".\n'
        '- If the person is not facing the robot/camera, do not classify as "robot".\n'
        '- IMPORTANT: Ignore any text overlays on the image (e.g., "ATTENTION: NO", "Pitch", "Yaw"). Focus only on the visual scene.\n'
        '- Do not infer emotions.\n'
        '- Do not invent objects.\n'
        '- Do not output any text outside the JSON.\n'
    )

def main():
    snapshots_dir = "logs/snapshots"
    output_dir = "analysis/vlm_log_validation"
    model = "llava-phi3"
    
    if not os.path.exists(snapshots_dir):
        print(f"Directory {snapshots_dir} not found.")
        return
        
    os.makedirs(output_dir, exist_ok=True)
    
    images = [f for f in os.listdir(snapshots_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not images:
        print(f"No images found in {snapshots_dir}.")
        return
        
    # Sort images by time (if possible) or name
    images.sort()
    
    results = []
    print(f"Validating VLM on {len(images)} snapshots from logs...")
    
    for img_name in images:
        # Infer state from filename: snap_T1_12345_state.jpg
        # Some filenames have spaces or different separators
        # We'll try to find the state at the end
        parts = img_name.replace(".jpg", "").split("_")
        state = parts[-1].strip() if parts else "unknown"
        
        img_path = os.path.join(snapshots_dir, img_name)
        img = cv2.imread(img_path)
        if img is None: continue
            
        small_frame = cv2.resize(img, (378, 378))
        _, buffer = cv2.imencode('.jpg', small_frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        prompt = get_vlm_prompt(state)
        
        payload = {
            "model": model,
            "prompt": prompt,
            "images": [img_base64],
            "stream": False,
            "format": "json",
            "options": {"temperature": 0.0}
        }
        
        t0 = time.time()
        try:
            response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=60)
            latency = (time.time() - t0) * 1000
            
            if response.status_code == 200:
                raw = response.json().get("response", "{}")
                if raw.startswith("```json"): raw = raw.strip("` \n").replace("json\n", "", 1)
                elif raw.startswith("```"): raw = raw.strip("` \n")
                
                try:
                    parsed = json.loads(raw)
                    inferred_target = parsed.get("attention_target", "unknown")
                    conf = parsed.get("confidence", "unknown")
                    summary = parsed.get("scene_summary", "")
                    
                    results.append({
                        "filename": img_name,
                        "log_state": state,
                        "vlm_target": inferred_target,
                        "vlm_confidence": conf,
                        "vlm_summary": summary,
                        "latency_ms": latency
                    })
                    print(f"[VLM] {img_name} ({state}) -> {inferred_target} | {conf} | {summary}")
                except Exception as e:
                    print(f"[ERR] Parse error for {img_name}: {e}")
            else:
                print(f"[ERR] HTTP {response.status_code} for {img_name}")
        except Exception as e:
            print(f"[ERR] Request failed for {img_name}: {e}")
            
    if results:
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(output_dir, "vlm_log_validation_results.csv"), index=False)
        print(f"\nValidation complete. CSV saved to {output_dir}/vlm_log_validation_results.csv")
        
        # Summary
        print("\nSummary of VLM detections on log snapshots:")
        print(df['vlm_target'].value_counts())

if __name__ == "__main__":
    main()
