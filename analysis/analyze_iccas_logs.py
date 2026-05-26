import argparse
import os
import shutil
import pandas as pd

from utils import load_data, preprocess_data
from metrics import get_protocol_validation, get_latency_summary, get_vlm_contribution, get_actuator_response, get_vlm_qualitative_examples, get_mediapipe_vlm_matrix_data, get_perception_timing_comparison, get_interaction_start_validation
from plots import plot_multimodal_timeline, plot_latency_breakdown, plot_mediapipe_vlm_matrix, plot_actuator_aligned, plot_ambiguous_cases, plot_3d_attention_space, plot_mediapipe_vlm_timing_comparison, plot_representative_multimodal_timeline_paper
from report_generator import save_tables, generate_markdown_report, generate_vlm_diagnostic_report

def main():
    parser = argparse.ArgumentParser(description="ICCAS Paper-Ready Analysis Pipeline")
    parser.add_argument('--logs_dir', type=str, default='logs', help='Directory containing logs')
    parser.add_argument('--output_dir', type=str, default='analysis/outputs', help='Directory to save outputs')
    
    args = parser.parse_args()
    
    # Clear the output directory to ensure no stale files remain
    if os.path.exists(args.output_dir):
        print(f"Clearing existing outputs in {args.output_dir}...")
        shutil.rmtree(args.output_dir, ignore_errors=True)
    os.makedirs(args.output_dir, exist_ok=True)
    
    print(f"Loading data from {args.logs_dir}...")
    df, summaries = load_data(args.logs_dir)
    
    if df.empty:
        print("No valid logs found. Exiting.")
        return
        
    print("Preprocessing data...")
    df = preprocess_data(df)
    
    metrics_dict = {}
    
    print("Calculating metrics...")
    metrics_dict['protocol_validation'] = get_protocol_validation(df)
    metrics_dict['latency_summary'] = get_latency_summary(df)
    metrics_dict['vlm_contribution'] = get_vlm_contribution(df)
    if not metrics_dict['vlm_contribution'].empty:
        cols_text = ['total_vlm_samples', 'non_empty_summary_rate', 'generic_summary_rate', 
                     'summary_label_consistency_rate', 'phone_keyword_count', 'robot_keyword_count', 
                     'elsewhere_keyword_count', 'no_person_keyword_count']
        cols_final = [c for c in ['condition', 'scenario', 'trial_id'] + cols_text if c in metrics_dict['vlm_contribution'].columns]
        metrics_dict['vlm_summary_text_analysis'] = metrics_dict['vlm_contribution'][cols_final]
        
    metrics_dict['vlm_qualitative_examples'] = get_vlm_qualitative_examples(df)
    metrics_dict['actuator_response'] = get_actuator_response(df)
    
    # New metrics
    metrics_dict['mediapipe_vlm_matrix'] = get_mediapipe_vlm_matrix_data(df)
    metrics_dict['perception_timing_comparison'] = get_perception_timing_comparison(df)
    
    start_val, start_sum = get_interaction_start_validation(df)
    metrics_dict['interaction_start_validation'] = start_val
    metrics_dict['interaction_start_summary'] = start_sum
    
    print("Saving tables...")
    save_tables(metrics_dict, args.output_dir)
    
    print("Generating figures...")
    fig_dir = os.path.join(args.output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    
    # 1. Timeline (Preferably Cond B, Scen 2)
    b2_trials = df[(df['condition'] == 'B') & (df['scenario'].astype(str) == '2')]['trial_id'].unique()
    target_trial = b2_trials[0] if len(b2_trials) > 0 else df['trial_id'].iloc[0]
    
    plot_representative_multimodal_timeline_paper(df[df['trial_id'] == target_trial], os.path.join(fig_dir, "fig_representative_multimodal_timeline_paper.png"))
    plot_multimodal_timeline(df[df['trial_id'] == target_trial], os.path.join(fig_dir, "fig_representative_multimodal_timeline.png")) # Keep original too if needed
    
    # 2. Latency
    if not metrics_dict['latency_summary'].empty:
        plot_latency_breakdown(metrics_dict['latency_summary'], os.path.join(fig_dir, "fig_latency_breakdown.png"))
        
    # 3. MediaPipe vs VLM Matrix
    plot_mediapipe_vlm_matrix(df, os.path.join(fig_dir, "fig_mediapipe_vlm_matrix.png"))
    
    # 4. Actuator aligned curves
    plot_actuator_aligned(df, os.path.join(fig_dir, "fig_actuator_response_aligned.png"))
    
    # 5. Ambiguous cases
    plot_ambiguous_cases(df, args.logs_dir, os.path.join(fig_dir, "fig_ambiguous_case_examples.png"))
    
    # New Timing Comparison Plot
    if not metrics_dict['perception_timing_comparison'].empty:
        plot_mediapipe_vlm_timing_comparison(metrics_dict['perception_timing_comparison'], os.path.join(fig_dir, "fig_mediapipe_vlm_timing_comparison.png"))
    
    # 6. Supplementary 3D plot
    supp_dir = os.path.join(args.output_dir, "supplementary")
    os.makedirs(supp_dir, exist_ok=True)
    plot_3d_attention_space(df[df['trial_id'] == target_trial], 
                            os.path.join(supp_dir, "fig_3d_head_pose_attention_space.png"),
                            os.path.join(supp_dir, "fig_3d_head_pose_attention_space.html"))
    
    print("Generating reports...")
    generate_markdown_report(metrics_dict, df, args.output_dir)
    generate_vlm_diagnostic_report(df, args.output_dir)
    
    print("Refined analysis complete. Outputs saved to", args.output_dir)

if __name__ == "__main__":
    main()
