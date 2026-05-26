import os
import json
import pandas as pd
import numpy as np

MANDATORY_COLUMNS = [
    "trial_id", "participant_id", "condition", "scenario", "timestamp", "elapsed_time_ms",
    "expected_state", "current_state", "previous_state", "state_transition", "source_of_decision",
    "mediapipe_face_detected", "mediapipe_is_looking", "mediapipe_pitch", "mediapipe_yaw", "mediapipe_roll", "mediapipe_face_center_x", "mediapipe_face_center_y",
    "vlm_enabled", "vlm_status", "vlm_request_id", "vlm_request_timestamp", "vlm_response_timestamp", "vlm_latency_ms", "vlm_parse_success",
    "vlm_robot_state", "vlm_person_present", "vlm_attention_target", "vlm_interaction_availability", "vlm_visible_objects", "vlm_scene_summary", "vlm_confidence", "vlm_raw_response", "vlm_error_message",
    "ambiguous_case", "vlm_uncertain", "semantic_support", "semantic_support_reason", "mediapipe_vlm_agreement",
    "audio_state", "audio_clip_name", "audio_position_ms", "audio_event",
    "neck_pitch", "neck_pan", "upper_eyelids", "lower_eyelids", "jaw_position", "motor_command_count",
    "event_note", "snapshot_path"
]

STATE_ALIASES = {
    "resume": "resume_interaction",
    "resuming": "resume_interaction",
    "distracted": "user_distracted"
}

def load_data(logs_dir):
    """Loads all CSV logs and JSON summaries from the given directory."""
    all_dfs = []
    all_summaries = []
    
    if not os.path.exists(logs_dir):
        return pd.DataFrame(), []
        
    for filename in sorted(os.listdir(logs_dir)):
        if filename.endswith(".csv"):
            filepath = os.path.join(logs_dir, filename)
            try:
                df = pd.read_csv(filepath)
                # Parse vlm_visible_objects from json string if present
                if 'vlm_visible_objects' in df.columns:
                    df['vlm_visible_objects'] = df['vlm_visible_objects'].apply(
                        lambda x: json.loads(x) if pd.notnull(x) and isinstance(x, str) and x.startswith('[') else x
                    )
                all_dfs.append(df)
            except Exception as e:
                print(f"Error loading {filepath}: {e}")
                
        elif filename.endswith("_summary.json"):
            filepath = os.path.join(logs_dir, filename)
            try:
                with open(filepath, 'r') as f:
                    all_summaries.append(json.load(f))
            except Exception as e:
                print(f"Error loading {filepath}: {e}")
                
    if all_dfs:
        combined_df = pd.concat(all_dfs, ignore_index=True)
        return combined_df, all_summaries
    return pd.DataFrame(), all_summaries

def validate_data(df, output_dir):
    """Validates the presence of mandatory columns and generates a validation report."""
    os.makedirs(output_dir, exist_ok=True)
    report_path = os.path.join(output_dir, "data_validation_report.md")
    
    if df.empty:
        with open(report_path, "w") as f:
            f.write("# Data Validation Report\n\nNo data loaded.")
        return False
        
    missing_cols = [col for col in MANDATORY_COLUMNS if col not in df.columns]
    present_cols = [col for col in MANDATORY_COLUMNS if col in df.columns]
    
    trials = df['trial_id'].unique() if 'trial_id' in df.columns else []
    
    with open(report_path, "w") as f:
        f.write("# Data Validation Report\n\n")
        f.write("## Columns\n")
        f.write(f"- **Missing Columns ({len(missing_cols)}):** {', '.join(missing_cols) if missing_cols else 'None'}\n")
        f.write(f"- **Present Columns ({len(present_cols)}):** {', '.join(present_cols)}\n\n")
        
        f.write("## Trials Overview\n")
        for trial in trials:
            trial_df = df[df['trial_id'] == trial]
            frames = len(trial_df)
            if 'elapsed_time_ms' in trial_df.columns:
                duration_s = (trial_df['elapsed_time_ms'].max() - trial_df['elapsed_time_ms'].min()) / 1000.0
            else:
                duration_s = 0
            
            vlm_inferences = trial_df['vlm_request_id'].nunique() if 'vlm_request_id' in trial_df.columns else 0
            transitions = trial_df['state_transition'].sum() if 'state_transition' in trial_df.columns else 0
            
            f.write(f"### Trial: {trial}\n")
            f.write(f"- Frames: {frames}\n")
            f.write(f"- Duration: {duration_s:.2f}s\n")
            f.write(f"- VLM Inferences: {vlm_inferences}\n")
            f.write(f"- State Transitions: {transitions}\n\n")
            
    return len(missing_cols) == 0

def preprocess_data(df):
    """Applies preprocessing like alias mapping and mapping string booleans."""
    if df.empty:
        return df
        
    df = df.copy()
    
    # Map state aliases
    if 'current_state' in df.columns:
        df['current_state'] = df['current_state'].replace(STATE_ALIASES)
    if 'expected_state' in df.columns:
        df['expected_state'] = df['expected_state'].replace(STATE_ALIASES)
    if 'previous_state' in df.columns:
        df['previous_state'] = df['previous_state'].replace(STATE_ALIASES)
        
    # Convert string booleans if necessary
    bool_cols = [
        'mediapipe_face_detected', 'mediapipe_is_looking', 'vlm_enabled', 
        'vlm_parse_success', 'ambiguous_case', 'vlm_uncertain', 
        'semantic_support', 'mediapipe_vlm_agreement'
    ]
    for col in bool_cols:
        if col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].map({'True': True, 'False': False, 'true': True, 'false': False, True: True, False: False})
            df[col] = df[col].fillna(False).astype(bool)
            
    # Ensure numerical columns are numeric
    num_cols = [
        'elapsed_time_ms', 'vlm_latency_ms', 'neck_pitch', 'neck_pan',
        'upper_eyelids', 'lower_eyelids', 'jaw_position'
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
            
    # Calculate mediapipe_category
    def get_mp_category(row):
        is_looking = row.get('mediapipe_is_looking', False)
        face_detected = row.get('mediapipe_face_detected', True) # Defaults to true if missing
        if is_looking:
            return 'looking'
        elif face_detected:
            return 'not_looking'
        else:
            return 'no_face'
            
    df['mediapipe_category'] = df.apply(get_mp_category, axis=1)
    
    # Recalculate strict ambiguous_case logic
    def is_ambiguous(row):
        mp_cat = row['mediapipe_category']
        vlm_target = str(row.get('vlm_attention_target', '')).lower()
        if vlm_target not in ['robot', 'phone', 'elsewhere']:
            return False # ignore any other/empty targets
            
        if mp_cat == 'looking' and vlm_target in ['phone', 'elsewhere']: return True
        if mp_cat == 'not_looking' and vlm_target == 'robot': return True
        if mp_cat == 'no_face' and vlm_target in ['robot', 'phone', 'elsewhere']: return True
        return False
        
    if 'vlm_attention_target' in df.columns:
        df['ambiguous_case'] = df.apply(is_ambiguous, axis=1)
            
    return df
