import csv
import json
import os
import time
import numpy as np
from datetime import datetime
import cv2


class StudyLogger:
    """
    Records every frame of an ICCAS trial to a CSV file.
    Saves a JSON summary at the end of the trial.
    """

    CSV_HEADERS = [
        "timestamp", "elapsed_time_ms", "trial_id", "participant_id", "condition", "scenario",
        "expected_state", "current_state", "previous_state", "state_transition", "source_of_decision", "ambiguous_case",
        "mediapipe_face_detected", "mediapipe_is_looking", "mediapipe_pitch", "mediapipe_yaw", 
        "mediapipe_roll", "mediapipe_face_center_x", "mediapipe_face_center_y",
        "vlm_person_present", "vlm_attention_target", "vlm_confidence", 
        "vlm_scene_summary", "vlm_prompt_version", "vlm_model_name", 
        "vlm_temperature", "vlm_prompt_hash", "vlm_raw_frame_path", 
        "vlm_parse_success", "vlm_latency_ms", "vlm_raw_response", "vlm_error_message",
        "audio_state", "audio_clip_name", "audio_position_ms", "audio_event",
        "neck_pitch", "neck_pan", "upper_eyelids", "lower_eyelids", "jaw_position",
        "motor_command_count", "event_note", "snapshot_path"
    ]

    def __init__(
        self,
        subject_id: str = "00",
        condition:  str = "A",
        scenario:   str = "1",
        trial_id:   str = "T1",
        repetition: int = 1,
        log_dir:    str = "logs",
    ):
        self.subject_id = subject_id
        self.condition  = condition
        self.scenario   = scenario
        self.trial_id   = trial_id
        self.repetition = repetition
        self.log_dir    = log_dir
        self.snapshots_dir = os.path.join(log_dir, "snapshots")

        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(self.snapshots_dir, exist_ok=True)

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = f"subj{subject_id}_cond{condition}_scen{scenario}_{trial_id}_rep{repetition}_{ts}"
        self.csv_path     = os.path.join(log_dir, f"{base}.csv")
        self.summary_path = os.path.join(log_dir, f"{base}_summary.json")

        self.start_time = time.time()

        # ── Internal tracking ─────────────────────────────────────────────
        self._prev_state:        str   = "sleeping"
        self._state_sequence:    list  = []
        self._state_entry_times: dict  = {}       # state → first entry timestamp
        self._detection_latencies: list = []      # ms from face_detected to person_detected
        self._action_latencies:    list = []      # ms from state decision to action
        self._face_first_seen:   float = 0.0     # for detection latency measurement
        self._state_decision_time: float = 0.0
        self._vlm_request_counter: int = 0

        # ── Write CSV header ──────────────────────────────────────────────
        with open(self.csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(self.CSV_HEADERS)

        print(f"[Logger] CSV → {self.csv_path}")

    # ─────────────────────────── Frame logging ───────────────────────────

    def log_event(
        self,
        current_state:   str,
        vision_results:  dict,
        vlm_result:      dict,
        audio_state:     str,
        motor_snapshot:  dict,
        motor_cmd_count: int,
        event_note:      str = "",
        expected_state:  str | None = None,
        sm_metrics:      dict | None = None,
        perf_metrics:    dict | None = None,
        frame:           np.ndarray | None = None,
        audio_clip:      str = "",
        audio_pos:       int = 0,
        audio_event:     str = "",
    ):
        """Log one frame. Call this every iteration of the experiment loop."""
        now      = time.time()
        ts_str   = datetime.fromtimestamp(now).strftime("%H:%M:%S.%f")[:-3]
        elapsed  = int((now - self.start_time) * 1000)
        sm = sm_metrics or {}
        perf = perf_metrics or {}

        # ── State change detection ────────────────────────────────────────
        state_transition = (current_state != self._prev_state)
        snapshot_path = ""
        if state_transition:
            self._on_state_change(current_state, now)
            if frame is not None:
                # e.g., snap_T003_12500_waiting.jpg
                fname = f"snap_{self.trial_id}_{elapsed}_{current_state}.jpg"
                snapshot_path = os.path.join(self.snapshots_dir, fname)
                cv2.imwrite(snapshot_path, frame)
        self._prev_state = current_state

        if expected_state is None:
            expected_state = current_state

        # ── Detection latency tracking ────────────────────────────────────
        face_detected = vision_results.get("face_detected", False)
        if face_detected and self._face_first_seen == 0.0:
            self._face_first_seen = now
        if not face_detected:
            self._face_first_seen = 0.0
        if current_state == "person_detected" and self._face_first_seen > 0.0 and state_transition:
            self._detection_latencies.append(int((now - self._face_first_seen) * 1000))

        # ── VLM fields (safe extraction) ──────────────────────────────────
        vlm = vlm_result or {}
        vlm_objects_str = json.dumps(vlm.get("visible_objects", []))
        
        # We simulate a request ID based on timestamps if we have one
        req_ts = vlm.get("request_timestamp", 0)
        req_id = f"REQ_{int(req_ts*1000)}" if req_ts else ""

        # ── Audio Fields ──
        audio_event = ""
        if event_note and "audio" in event_note.lower():
            audio_event = event_note

        row = [
            ts_str,
            elapsed,
            self.trial_id,
            self.subject_id,
            self.condition,
            self.scenario,
            expected_state,
            current_state,
            sm.get("previous_state", ""),
            state_transition,
            sm.get("source_of_decision", ""),
            sm.get("ambiguous_case", False),
            vision_results.get("face_detected", False),
            vision_results.get("is_looking", False),
            round(vision_results.get("pitch", 0.0), 2),
            round(vision_results.get("yaw", 0.0), 2),
            round(vision_results.get("roll", 0.0), 2),
            round(vision_results.get("face_center_x", 0.0), 2),
            round(vision_results.get("face_center_y", 0.0), 2),
            vlm.get("person_present", ""),
            vlm.get("attention_target", "unknown"),
            vlm.get("confidence", "unknown"),
            vlm.get("scene_summary", ""),
            vlm.get("vlm_prompt_version", ""),
            vlm.get("vlm_model_name", ""),
            vlm.get("vlm_temperature", 0.0),
            vlm.get("vlm_prompt_hash", ""),
            "", # vlm_raw_frame_path
            vlm.get("vlm_parse_success", False),
            vlm.get("inference_time_ms", 0),
            vlm.get("vlm_raw_response", ""),
            vlm.get("vlm_error_message", ""),
            audio_state,
            audio_clip,
            audio_pos,
            audio_event,
            motor_snapshot.get("neck_pitch", 0),
            motor_snapshot.get("neck_pan", 0),
            motor_snapshot.get("upper_eyelids", 0),
            motor_snapshot.get("lower_eyelids", 0),
            motor_snapshot.get("jaw_position", 0),
            motor_cmd_count,
            event_note,
            snapshot_path,
        ]

        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(row)

    # ─────────────────────────── State tracking ──────────────────────────

    def _on_state_change(self, new_state: str, now: float):
        if new_state not in self._state_sequence:
            self._state_sequence.append(new_state)
        if new_state not in self._state_entry_times:
            self._state_entry_times[new_state] = datetime.fromtimestamp(now).strftime(
                "%H:%M:%S.%f"
            )[:-3]

    # ─────────────────────────── Summary ─────────────────────────────────

    def save_summary(self, sm_metrics: dict | None = None, vlm_metrics: dict | None = None, notes: str = ""):
        """
        Write JSON summary.
        """
        sm = sm_metrics or {}
        vlm = vlm_metrics or {}
        ev = sm.get("event_times", {})

        mean_det = (
            round(sum(self._detection_latencies) / len(self._detection_latencies))
            if self._detection_latencies else None
        )
        mean_act = (
            round(sum(self._action_latencies) / len(self._action_latencies))
            if self._action_latencies else None
        )
        
        total_reqs = vlm.get("vlm_total_requests", 0)
        succ_reqs = vlm.get("vlm_successful_requests", 0)
        parse_rate = (succ_reqs / total_reqs * 100) if total_reqs > 0 else 0.0
        
        support_count = sm.get("semantic_support_count", 0)
        attn_losses = sm.get("n_attention_losses", 0)
        support_rate = (support_count / attn_losses * 100) if attn_losses > 0 else 0.0

        summary = {
            "trial_id":                   self.trial_id,
            "participant_id":             self.subject_id,
            "condition":                  self.condition,
            "scenario":                   self.scenario,
            "trial_start_time":           datetime.fromtimestamp(self.start_time).isoformat(),
            "trial_end_time":             datetime.now().isoformat(),
            
            "person_detected_time":       ev.get("person_detected_time"),
            "attention_detected_time":    ev.get("attention_detected_time"),
            "speech_start_time":          ev.get("speech_start_time"),
            "distraction_detected_time":  ev.get("distraction_detected_time"),
            "pause_triggered_time":       ev.get("pause_triggered_time"),
            "attention_recovered_time":   ev.get("attention_recovered_time"),
            "resume_triggered_time":      ev.get("resume_triggered_time"),
            "waiting_timeout_time":       ev.get("waiting_timeout_time"),
            "sleeping_return_time":       ev.get("sleeping_return_time"),
            
            "state_sequence":             self._state_sequence,
            "number_of_state_transitions": sm.get("n_transitions", 0),
            "number_of_attention_losses": attn_losses,
            "number_of_resumes":          sm.get("n_resumes", 0),
            
            "mean_detection_latency_ms":  mean_det,
            "mean_action_latency_ms":     mean_act,
            "mean_total_latency_ms":      None,
            
            "vlm_model_name":             vlm.get("vlm_model_name", ""),
            "vlm_prompt_version":         vlm.get("vlm_prompt_version", ""),
            "vlm_total_requests":         total_reqs,
            "vlm_successful_requests":    succ_reqs,
            "vlm_failed_requests":        vlm.get("vlm_failed_requests", 0),
            "vlm_parse_success_rate":     parse_rate,
            "vlm_mean_latency_ms":        vlm.get("vlm_mean_latency_ms", 0),
            "vlm_attention_target_counts": vlm.get("vlm_attention_target_counts", {}),
            "vlm_confidence_counts":      vlm.get("vlm_confidence_counts", {}),
            "phone_detection_count":      vlm.get("vlm_attention_target_counts", {}).get("phone", 0),
            "elsewhere_detection_count":  vlm.get("vlm_attention_target_counts", {}).get("elsewhere", 0),
            "none_detection_count":       vlm.get("vlm_attention_target_counts", {}).get("none", 0),
            
            "ambiguous_cases_count":      sm.get("ambiguous_cases_count", 0),
            "ambiguous_case_rate":        sm.get("ambiguous_case_rate", 0),
            "mediapipe_vlm_agreement_rate": sm.get("mediapipe_vlm_agreement_rate", 0),
            "semantic_support_count":     support_count,
            "semantic_support_rate":      support_rate,
            
            "motor_commands_count":       sm.get("motor_commands_count", 0),
        }

        with open(self.summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=4, ensure_ascii=False)

        print(f"[Logger] Summary → {self.summary_path}")
        return summary
