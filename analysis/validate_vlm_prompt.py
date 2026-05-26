import argparse
import os
import cv2
import base64
import json
import requests
import time
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def get_vlm_prompt():
    return (
        "Classify the participant's attention target from the robot's perspective.\n"
        "Return only JSON:\n"
        "{\n"
        '  "scene_summary": "describe the person\'s action in 1 sentence",\n'
        '  "person_present": true/false,\n'
        '  "attention_target": "robot" or "phone" or "elsewhere" or "none",\n'
        '  "confidence": "low" or "medium" or "high"\n'
        "}\n"
        "Step-by-step: First describe what the person is doing, then classify the target based on that description.\n"
        "Rules:\n"
        '- "robot": facing and looking directly at the camera/robot.\n'
        '- "phone": clearly using/looking at a smartphone.\n'
        '- "elsewhere": looking away (at hands, desk, or side), no phone seen.\n'
        '- "none": no person.\n'
        "- Important: The 'attention_target' must match the action described in 'scene_summary'."
    )

def main():
    parser = argparse.ArgumentParser(description="VLM Prompt Validation Pretest")
    parser.add_argument('--frames_dir', type=str, default='validation_frames', help='Directory containing labeled test images')
    parser.add_argument('--output_dir', type=str, default='analysis/vlm_validation', help='Directory to save validation outputs')
    parser.add_argument('--model', type=str, default='llava-phi3', help='Ollama model to test')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.frames_dir):
        print(f"Frames directory {args.frames_dir} not found. Creating it.")
        os.makedirs(args.frames_dir, exist_ok=True)
        print("Please populate this directory with images named according to their true label.")
        print("Example: 'robot_1.jpg', 'phone_2.jpg', 'elsewhere_1.jpg', 'none_1.jpg'")
        return
        
    os.makedirs(args.output_dir, exist_ok=True)
    
    images = [f for f in os.listdir(args.frames_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not images:
        print(f"No images found in {args.frames_dir}. Please add test images.")
        return
        
    prompt = get_vlm_prompt()
    results = []
    
    print(f"Validating {len(images)} images using {args.model}...")
    
    for img_name in images:
        # Ground truth derived from filename prefix (e.g., 'phone_test1.jpg' -> 'phone')
        expected_target = "unknown"
        for target in ["robot", "phone", "elsewhere", "none"]:
            if target in img_name.lower():
                expected_target = target
                break
                
        img_path = os.path.join(args.frames_dir, img_name)
        img = cv2.imread(img_path)
        if img is None: continue
            
        small_frame = cv2.resize(img, (378, 378))
        _, buffer = cv2.imencode('.jpg', small_frame)
        img_base64 = base64.b64encode(buffer).decode('utf-8')
        
        payload = {
            "model": args.model,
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
                    results.append({
                        "image": img_name,
                        "expected_target": expected_target,
                        "inferred_target": inferred_target,
                        "confidence": conf,
                        "latency_ms": latency,
                        "parse_success": True,
                        "raw_response": raw
                    })
                    print(f"[OK] {img_name}: Expected={expected_target}, Inferred={inferred_target} ({latency:.0f}ms)")
                except Exception as e:
                    results.append({
                        "image": img_name,
                        "expected_target": expected_target,
                        "inferred_target": "parse_error",
                        "confidence": "none",
                        "latency_ms": latency,
                        "parse_success": False,
                        "raw_response": raw
                    })
                    print(f"[ERROR] {img_name}: Parse Failed")
            else:
                print(f"[ERROR] {img_name}: HTTP {response.status_code}")
        except Exception as e:
            print(f"[ERROR] {img_name}: Request failed - {e}")
            
    if not results: return
    
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(args.output_dir, "table_vlm_prompt_validation.csv"), index=False)
    
    # Generate Matrix
    vlm_cats = ['robot', 'phone', 'elsewhere', 'none', 'unknown', 'parse_error']
    matrix = pd.crosstab(
        pd.Categorical(df['expected_target'], categories=['robot', 'phone', 'elsewhere', 'none', 'unknown']),
        pd.Categorical(df['inferred_target'], categories=vlm_cats),
        dropna=False
    )
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Greens", cbar=False)
    plt.title("VLM Prompt Validation Matrix")
    plt.xlabel("Inferred Target")
    plt.ylabel("Expected Target (from filename)")
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "fig_vlm_prompt_validation_matrix.png"), dpi=300)
    plt.close()
    
    # Generate Diagnostic Report
    report_path = os.path.join(args.output_dir, "VLM_DIAGNOSTIC_REPORT.md")
    accuracy = (df['expected_target'] == df['inferred_target']).mean()
    parse_rate = df['parse_success'].mean()
    
    with open(report_path, "w") as f:
        f.write("# VLM Pretest Diagnostic Report\n\n")
        f.write(f"- **Model:** {args.model}\n")
        f.write(f"- **Images Tested:** {len(df)}\n")
        f.write(f"- **Parse Success Rate:** {parse_rate*100:.1f}%\n")
        f.write(f"- **Accuracy (Exact Match):** {accuracy*100:.1f}%\n\n")
        
        # Recommendation logic
        robot_ratio = (df['inferred_target'] == 'robot').mean()
        phone_images = df[df['expected_target'] == 'phone']
        phone_detection_count = (phone_images['inferred_target'] == 'phone').sum() if not phone_images.empty else -1
        categories_used = df['inferred_target'].nunique()
        
        warnings = []
        if robot_ratio > 0.90:
            warnings.append("WARNING: Más del 90% de salidas son 'robot'.")
        if phone_detection_count == 0:
            warnings.append("WARNING: phone_detection_count = 0 en imágenes phone.")
        if parse_rate < 0.95:
            warnings.append("WARNING: parse_success_rate < 0.95.")
        if categories_used < 3:
            warnings.append("WARNING: El modelo usó menos de 3 categorías distintas.")
            
        f.write("### Warnings\n")
        if warnings:
            for w in warnings:
                f.write(f"- {w}\n")
        else:
            f.write("- Ninguno detectado.\n")
            
        f.write("\n### Recomendación Final\n")
        if warnings:
            f.write("**prompt_needs_revision**\n")
            f.write("No continuar con recolección oficial hasta corregir el prompt o el modelo.\n")
        else:
            f.write("**prompt_valid_for_collection**\n")
        
    print(f"\nValidation complete. Outputs saved to {args.output_dir}")

if __name__ == "__main__":
    main()
