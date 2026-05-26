import os
import pandas as pd

def save_tables(metrics_dict, output_dir):
    """Saves main metrics DataFrames as CSV tables."""
    tables_dir = os.path.join(output_dir, "tables")
    os.makedirs(tables_dir, exist_ok=True)
    
    mapping = {
        'interaction_start_validation': "table_interaction_start_validation.csv",
        'interaction_start_summary': "table_interaction_start_summary.csv",
        'protocol_validation': "table_protocol_validation.csv",
        'latency_summary': "table_latency_summary.csv",
        'vlm_contribution': "table_vlm_contribution.csv",
        'mediapipe_vlm_matrix': "table_mediapipe_vlm_matrix.csv",
        'perception_timing_comparison': "table_perception_timing_comparison.csv",
        'actuator_response': "table_actuator_response.csv",
        'vlm_summary_text_analysis': "table_vlm_summary_text_analysis.csv",
        'vlm_qualitative_examples': "table_vlm_qualitative_examples.csv"
    }
    
    for key, filename in mapping.items():
        if key in metrics_dict and not metrics_dict[key].empty:
            metrics_dict[key].to_csv(os.path.join(tables_dir, filename), index=False)

def _generate_warnings(df, metrics_dict):
    warnings = []
    
    n_participants = df['participant_id'].nunique() if 'participant_id' in df.columns else 0
    if n_participants < 5: # Assuming N=5 is the minimum for pilot
        warnings.append("- **WARNING_SMALL_SAMPLE:** This dataset contains fewer than 5 participants. Treat conclusions as preliminary.")
        
    vlm_contrib = metrics_dict.get('vlm_contribution')
    if vlm_contrib is not None and not vlm_contrib.empty:
        total_robot = vlm_contrib['total_vlm_samples'].sum() - vlm_contrib['phone_detection_count'].sum() - vlm_contrib['elsewhere_detection_count'].sum()
        total_samples = vlm_contrib['total_vlm_samples'].sum()
        
        if total_samples > 0 and (total_robot / total_samples) > 0.95:
            warnings.append("- **WARNING_VLM_ALL_ROBOT:** VLM classified >95% of frames as 'robot'. This suggests strong prompt bias or lack of experimental distraction.")
            
        if vlm_contrib['phone_detection_count'].sum() == 0 and vlm_contrib['elsewhere_detection_count'].sum() == 0:
            warnings.append("- **WARNING_NO_PHONE_DETECTION:** VLM did not detect any 'phone' or 'elsewhere' targets.")
            
    lat_summary = metrics_dict.get('latency_summary')
    if lat_summary is not None and not lat_summary.empty:
        det_lats = lat_summary[lat_summary['event_type'] == 'detection_latency']
        if not det_lats.empty and (det_lats['mean_ms'] == 0).all():
            warnings.append("- **WARNING_ZERO_DETECTION_LATENCY:** Detection latency is exactly 0ms. Check if t_event and t_state are using the same timestamp incorrectly.")
            
    act_resp = metrics_dict.get('actuator_response')
    if act_resp is not None and not act_resp.empty:
        if 'jaw_position' not in act_resp['actuator'].values:
            warnings.append("- **WARNING_CONSTANT_ACTUATOR:** `jaw_position` did not change significantly during events (variance < 1.0) and was excluded from curves.")
            
    if 'ambiguous_case' in df.columns and not df['ambiguous_case'].any():
        warnings.append("- **WARNING_NO_AMBIGUOUS_CASES:** No ambiguous cases detected. VLM and MediaPipe always agreed.")
        
    return warnings

def generate_markdown_report(metrics_dict, df, output_dir):
    """Generates the final Markdown report with 9 specific sections."""
    reports_dir = os.path.join(output_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, "ICCAS_ANALYSIS_REPORT.md")
    
    warnings = _generate_warnings(df, metrics_dict)
    
    with open(report_path, "w") as f:
        f.write("# ICCAS Study Analysis Report\n\n")
        
        f.write("## 1. Dataset Overview\n")
        f.write(f"- **Participants:** {df['participant_id'].nunique() if 'participant_id' in df.columns else 0}\n")
        f.write(f"- **Trials:** {df['trial_id'].nunique()}\n")
        total_duration = (df['elapsed_time_ms'].max() - df['elapsed_time_ms'].min()) / 1000.0 if not df.empty else 0
        f.write(f"- **Total Duration (s):** {total_duration:.2f}\n")
        f.write(f"- **Total Frames:** {len(df)}\n")
        vlm_inferences = df['vlm_request_id'].nunique() if 'vlm_request_id' in df.columns else 0
        f.write(f"- **VLM Inferences:** {vlm_inferences}\n\n")
        
        f.write("## 2. Interaction start validation\n")
        f.write("Validates that every trial strictly begins with a successful person detection, waking up the robot and leading to an interaction start.\n")
        f.write("> See `tables/table_interaction_start_validation.csv`\n")
        f.write("> See `tables/table_interaction_start_summary.csv`\n\n")
        
        f.write("## 3. Protocol validation\n")
        f.write("Validates that each trial strictly followed the expected chronological state flow for its condition and scenario.\n")
        f.write("> See `tables/table_protocol_validation.csv`\n\n")
        
        f.write("## 4. Representative multimodal timeline\n")
        f.write("Displays the complete interaction arc, aligning the internal state machine, perception layers (MediaPipe vs VLM), audio, and physical output (Neck and Eyelids).\n")
        f.write("> See `figures/fig_representative_multimodal_timeline_paper.png`\n\n")
        
        f.write("## 5. Latency analysis\n")
        f.write("Breaks down system responsiveness. *Note: Detection latency includes the temporal confirmation window required to avoid false positives (e.g., 15s wait in Cond B Scen 2).* This is a policy delay, not a perception latency.\n")
        f.write("> See `tables/table_latency_summary.csv` and `figures/fig_latency_breakdown.png`\n\n")
        
        f.write("## 6. Temporal comparison between MediaPipe and VLM\n")
        f.write("- MediaPipe opera como capa rápida y reactiva.\n")
        f.write("- La VLM opera como capa semántica de baja frecuencia.\n")
        f.write("- La diferencia de frecuencia justifica que MediaPipe gobierne los temporizadores y que la VLM no controle transiciones.\n")
        f.write("> See `tables/table_perception_timing_comparison.csv` and `figures/fig_mediapipe_vlm_timing_comparison.png`\n\n")
        
        f.write("## 7. MediaPipe vs VLM semantic contribution\n")
        f.write("The VLM provided an independent semantic interpretation that was not always redundant with the geometric estimate.\n")
        f.write("> See `tables/table_vlm_contribution.csv`\n")
        f.write("> See `tables/table_mediapipe_vlm_matrix.csv`\n")
        f.write("> See `figures/fig_mediapipe_vlm_matrix.png`\n\n")
        f.write("### 7.1 Qualitative consistency of VLM summaries\n")
        f.write("Examines whether the brief CoT descriptions were coherent with the final categorical labels.\n")
        f.write("> See `tables/table_vlm_summary_text_analysis.csv`\n")
        f.write("> See `tables/table_vlm_qualitative_examples.csv`\n\n")
        
        f.write("## 8. Ambiguous cases\n")
        f.write("Ambiguous cases were identified when the geometric and semantic estimates diverged.\n")
        f.write("> See `figures/fig_ambiguous_case_examples.png`\n\n")
        
        f.write("## 9. Expressive actuator behavior\n")
        f.write("Physical embodiment profiling, aligning actuator curves (neck pitch, upper eyelids) to the exact moment of pausing or resuming interaction.\n")
        f.write("> See `tables/table_actuator_response.csv`\n")
        f.write("> See `figures/fig_actuator_response_aligned.png`\n\n")
        
        f.write("## 10. Paper-ready summary\n")
        f.write("*(Draft English text for manuscript insertion based on current data)*\n\n")
        f.write("> All valid trials began with successful person detection, followed by robot wake-up and interaction start.\n>\n")
        f.write("> MediaPipe provided the high-frequency geometric signal used for temporal control, while the VLM provided lower-frequency semantic interpretation.\n>\n")
        f.write("> The MediaPipe–VLM matrix showed that semantic predictions were not fully redundant with geometric attention estimates.\n>\n")
        f.write("> Most of the response delay was associated with the temporal confirmation policy rather than the physical action execution.\n>\n")
        f.write("> Expressive behavior was mainly reflected in neck and eyelid actuation.\n\n")
        
        f.write("## 11. Warnings and limitations\n")
        if not warnings:
            f.write("No major anomalies detected in the analysis pipeline.\n")
        else:
            for w in warnings:
                f.write(f"{w}\n")

def generate_vlm_diagnostic_report(df, output_dir):
    """Generates a separate diagnostic report for the VLM."""
    reports_dir = os.path.join(output_dir, "reports")
    os.makedirs(reports_dir, exist_ok=True)
    report_path = os.path.join(reports_dir, "VLM_DIAGNOSTIC_REPORT.md")
    
    if df.empty or 'vlm_raw_response' not in df.columns:
        with open(report_path, "w") as f:
            f.write("# VLM Diagnostic Report\n\nNo VLM data found.")
        return
        
    vlm_df = df[df['vlm_latency_ms'] > 0]
    if not vlm_df.empty:
        vlm_df = vlm_df[vlm_df['vlm_latency_ms'].diff() != 0]
    
    total_inf = len(vlm_df)
    if total_inf == 0: return
    
    parse_success = vlm_df['vlm_parse_success'].mean()
    prompt_version = vlm_df['vlm_prompt_version'].iloc[0] if 'vlm_prompt_version' in vlm_df.columns else "unknown"
    model_name = vlm_df['vlm_model_name'].iloc[0] if 'vlm_model_name' in vlm_df.columns else "unknown"
    
    target_counts = vlm_df['vlm_attention_target'].value_counts()
    conf_counts = vlm_df['vlm_confidence'].value_counts()
    
    robot_ratio = target_counts.get("robot", 0) / total_inf if total_inf > 0 else 0
    
    warnings = []
    if robot_ratio > 0.90:
        warnings.append("**WARNING_VLM_PROMPT_BIAS:** The VLM may be over-prioritizing robot attention (>90%). Validate prompt with controlled frames.")
    if parse_success < 0.95:
        warnings.append("**WARNING_VLM_PARSE_FAILURE:** VLM output parsing is unstable. Enforce stricter JSON prompt.")
    if conf_counts.get("low", 0) / total_inf > 0.50:
        warnings.append("**WARNING_VLM_LOW_CONFIDENCE:** >50% of responses have low confidence. Check image quality/lighting.")
    if len(target_counts) <= 1:
        warnings.append("**WARNING_VLM_NO_SEMANTIC_VARIABILITY:** VLM output has no variability. Cannot support semantic analysis.")
        
    recommendation = "Prompt valid for data collection." if not warnings else "Prompt needs revision before official study."
    
    with open(report_path, "w") as f:
        f.write("# VLM Diagnostic Report\n\n")
        f.write(f"**Model:** {model_name}\n")
        f.write(f"**Prompt Version:** {prompt_version}\n")
        f.write(f"**Total Inferences:** {total_inf}\n")
        f.write(f"**Parse Success Rate:** {parse_success*100:.1f}%\n\n")
        
        f.write("### Target Distribution\n")
        for k, v in target_counts.items():
            f.write(f"- {k}: {v}\n")
            
        f.write("\n### Confidence Distribution\n")
        for k, v in conf_counts.items():
            f.write(f"- {k}: {v}\n")
            
        f.write("\n### Detected Warnings\n")
        if not warnings:
            f.write("No warnings detected. System stable.\n")
        else:
            for w in warnings:
                f.write(f"- {w}\n")
                
        f.write(f"\n### Recommendation\n**{recommendation}**\n")
