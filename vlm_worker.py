import threading
import time
import json
import queue
import base64
import requests
import cv2
import numpy as np
import traceback

class VLMWorker:
    """
    Background worker that classifies the scene using Ollama (VLM).
    
    Provides situational awareness from the robot's egocentric perspective,
    contextualized by the robot's internal state. Does NOT control the robot.
    """

    def __init__(self, model_id="llava-phi3", host="http://localhost:11434"):
        self.model_id = model_id
        self.host = host
        self.running = True
        self._input_q = queue.Queue(maxsize=1)
        
        # Default result structure
        self._last_res = {
            "person_present": None,
            "attention_target": "unknown",
            "confidence": "low",
            "scene_summary": "VLM starting up...",
            # Deprecated fields kept for backward compatibility with downstream processing
            "robot_state": "deprecated",
            "interaction_availability": "deprecated",
            "visible_objects": [],
            "confidence": "low",
            "vlm_parse_success": False,
            "vlm_raw_response": "",
            "vlm_error_message": "",
            "vlm_status": "idle",
            "inference_time_ms": 0,
            "timestamp": time.time(),
            "request_timestamp": 0.0
        }

        # Aggregate metrics
        self.vlm_total_requests = 0
        self.vlm_successful_requests = 0
        self.vlm_failed_requests = 0
        self.vlm_parse_failures = 0
        self.vlm_latencies = []
        self.vlm_attention_target_counts = {}
        self.vlm_interaction_availability_counts = {}
        self.vlm_confidence_counts = {}
        self.vlm_unknown_count = 0
        self.vlm_low_confidence_count = 0

        self._ensure_ollama_running()

        self._thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._thread.start()

    def _ensure_ollama_running(self):
        import socket
        import subprocess
        def is_open():
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                return s.connect_ex(('localhost', 11434)) == 0
                
        if not is_open():
            print("[VLM] Ollama service not found. Starting local Ollama engine...")
            try:
                subprocess.Popen(["ollama", "serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                for _ in range(30):
                    if is_open():
                        print("[VLM] Local Ollama engine is now running.")
                        break
                    time.sleep(0.5)
            except Exception as e:
                print(f"[VLM] Warning: Could not auto-start ollama: {e}")

    def _warmup_model(self):
        print(f"[VLM] Warming up {self.model_id} model... (this may take up to 45s on CPU/first GPU load)")
        try:
            # Create a dummy image to trigger the vision encoder loading
            import numpy as np
            dummy_img = np.zeros((336, 336, 3), dtype=np.uint8)
            _, buffer = cv2.imencode('.jpg', dummy_img)
            img_b64 = base64.b64encode(buffer).decode('utf-8')

            payload = {
                "model": self.model_id,
                "prompt": "hi",
                "images": [img_b64],
                "stream": False
            }
            # This triggers Ollama to load both LLM and Vision weights.
            resp = requests.post(f"{self.host}/api/generate", json=payload, timeout=120)
            if resp.status_code == 200:
                print(f"[VLM] Warmup complete for {self.model_id}. Vision encoder ready.")
            else:
                print(f"[VLM] Warmup failed (HTTP {resp.status_code}). Check memory or model tag.")
        except Exception as e:
            print(f"[VLM] Warmup warning: {e}")

    def _worker_loop(self):
        print(f"[VLM] Ollama Worker started using model: {self.model_id}")
        self._warmup_model()
        
        while self.running:
            try:
                # Wait for a request (frame + metadata)
                task = self._input_q.get(timeout=1.0)
                frame = task.get("frame")
                # Extra fields are kept for potential logging but NOT passed to VLM prompt
                current_state = task.get("current_state", "unknown")
                condition = task.get("condition", "unknown")
                scenario = task.get("scenario", "unknown")
                trial_id = task.get("trial_id", "unknown")
                participant_id = task.get("participant_id", "unknown")
                elapsed_time_ms = task.get("elapsed_time_ms", 0)
                request_timestamp = time.time()
                
                self._last_res["vlm_status"] = "running"
                self.vlm_total_requests += 1
                
                t0 = time.time()
                
                # Resize frame to Llava-Phi3 native vision encoder resolution (336x336)
                # to drastically reduce VRAM usage and prevent Error 500 (OOM).
                small_frame = cv2.resize(frame, (336, 336))
                
                # Encode resized frame
                _, buffer = cv2.imencode('.jpg', small_frame)
                img_base64 = base64.b64encode(buffer).decode('utf-8')

                # VLM Lean Prompt v4.0 - Official for ICCAS Study
                # Acts as an Independent Semantic Observer, decoupled from MediaPipe and robot state.
                prompt_template = (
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
                
                # We will hash the template without the variable parts if needed, but a static string is fine.
                import hashlib
                vlm_prompt_version = "v5.0_ultralean"
                vlm_prompt_hash = hashlib.md5(prompt_template.encode()).hexdigest()


                # Call Ollama API
                payload = {
                    "model": self.model_id,
                    "prompt": prompt_template,
                    "images": [img_base64],
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": 0.0
                    }
                }

                try:
                    response = requests.post(f"{self.host}/api/generate", json=payload, timeout=200)
                    inf_time = time.time() - t0
                    self.vlm_latencies.append(inf_time * 1000)
                    
                    if response.status_code == 200:
                        raw_response = response.json().get("response", "{}")
                        self.vlm_successful_requests += 1
                        
                        # Clean up markdown formatting if the model wrapped the JSON
                        if raw_response.startswith("```json"):
                            raw_response = raw_response.strip("` \n").replace("json\n", "", 1)
                        elif raw_response.startswith("```"):
                            raw_response = raw_response.strip("` \n")
                            
                        try:
                            parsed = json.loads(raw_response)
                            
                            # Valid parsing
                            self._last_res = {
                                "person_present": parsed.get("person_present", False),
                                "attention_target": parsed.get("attention_target", "unknown"),
                                "confidence": parsed.get("confidence", "low"),
                                "scene_summary": parsed.get("scene_summary", "Parsed correctly"),
                                # Deprecated fields
                                "robot_state": "deprecated",
                                "interaction_availability": "deprecated",
                                "visible_objects": [],
                                "vlm_parse_success": True,
                                "vlm_raw_response": raw_response,
                                "vlm_error_message": "",
                                "vlm_status": "success",
                                "inference_time_ms": int(inf_time * 1000),
                                "timestamp": time.time(),
                                "request_timestamp": request_timestamp,
                                "vlm_prompt_version": vlm_prompt_version,
                                "vlm_prompt_hash": vlm_prompt_hash,
                                "vlm_model_name": self.model_id,
                                "vlm_temperature": 0.0
                            }
                            
                            # Metrics
                            attn = self._last_res["attention_target"]
                            avail = self._last_res["interaction_availability"]
                            conf = self._last_res["confidence"]
                            
                            self.vlm_attention_target_counts[attn] = self.vlm_attention_target_counts.get(attn, 0) + 1
                            self.vlm_interaction_availability_counts[avail] = self.vlm_interaction_availability_counts.get(avail, 0) + 1
                            self.vlm_confidence_counts[conf] = self.vlm_confidence_counts.get(conf, 0) + 1
                            
                            if attn == "unknown": self.vlm_unknown_count += 1
                            if conf == "low": self.vlm_low_confidence_count += 1
                            
                            print(f"[VLM] Inferred: {attn} | Conf: {conf} ({inf_time:.2f}s)")
                            
                        except json.JSONDecodeError as e:
                            self.vlm_parse_failures += 1
                            # Safe fallback
                            self._last_res = {
                                "person_present": None,
                                "attention_target": "unknown",
                                "confidence": "low",
                                "scene_summary": "VLM output could not be parsed.",
                                "robot_state": "deprecated",
                                "interaction_availability": "deprecated",
                                "visible_objects": [],
                                "vlm_parse_success": False,
                                "vlm_raw_response": raw_response,
                                "vlm_error_message": str(e),
                                "vlm_status": "success",  # The request succeeded, but parse failed
                                "inference_time_ms": int(inf_time * 1000),
                                "timestamp": time.time(),
                                "request_timestamp": request_timestamp,
                                "vlm_prompt_version": vlm_prompt_version,
                                "vlm_prompt_hash": vlm_prompt_hash,
                                "vlm_model_name": self.model_id,
                                "vlm_temperature": 0.0
                            }
                            print(f"[VLM] Parse error: {e}")
                    else:
                        self.vlm_failed_requests += 1
                        self._last_res["vlm_status"] = "error"
                        self._last_res["vlm_error_message"] = f"HTTP {response.status_code}"
                        self._last_res["vlm_parse_success"] = False
                        print(f"[VLM] Ollama error: {response.status_code}")
                except Exception as e:
                    self.vlm_failed_requests += 1
                    self._last_res["vlm_status"] = "error"
                    self._last_res["vlm_error_message"] = str(e)
                    self._last_res["vlm_parse_success"] = False
                    self._last_res["scene_summary"] = "Connection to Ollama failed."
                    print(f"[VLM] Request failed: {e}")

            except queue.Empty:
                continue
            except Exception as e:
                print(f"[VLM] Worker error: {e}")
                traceback.print_exc()

    def analyze_frame(self, **kwargs):
        """Submit a frame and robot context for analysis.
        Expects: frame, condition, scenario, trial_id, participant_id, elapsed_time_ms
        """
        # Empty the queue first to ensure we only analyze the most recent frame
        while not self._input_q.empty():
            try:
                self._input_q.get_nowait()
            except queue.Empty:
                break

        if "frame" in kwargs:
            kwargs["frame"] = kwargs["frame"].copy()
            
        try:
            self._input_q.put_nowait(kwargs)
        except queue.Full:
            pass

    def get_latest_result(self) -> dict:
        """Return the most recent VLM result dict."""
        return dict(self._last_res)

    def get_aggregate_metrics(self) -> dict:
        return {
            "vlm_total_requests": self.vlm_total_requests,
            "vlm_successful_requests": self.vlm_successful_requests,
            "vlm_failed_requests": self.vlm_failed_requests,
            "vlm_parse_failures": self.vlm_parse_failures,
            "vlm_mean_latency_ms": int(np.mean(self.vlm_latencies)) if self.vlm_latencies else 0,
            "vlm_max_latency_ms": int(np.max(self.vlm_latencies)) if self.vlm_latencies else 0,
            "vlm_attention_target_counts": self.vlm_attention_target_counts,
            "vlm_interaction_availability_counts": self.vlm_interaction_availability_counts,
            "vlm_confidence_counts": self.vlm_confidence_counts,
            "vlm_unknown_count": self.vlm_unknown_count,
            "vlm_low_confidence_count": self.vlm_low_confidence_count,
        }

    def stop(self):
        self.running = False
