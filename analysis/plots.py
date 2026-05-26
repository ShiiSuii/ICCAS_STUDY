import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.patches as mpatches
import os
import cv2
import numpy as np
import pandas as pd

def _get_state_colors():
    return {
        "sleeping": "#E0E0E0",
        "person_detected": "#FFF59D",
        "attention_detected": "#C5E1A5",
        "interacting": "#81C784",
        "user_distracted": "#FFCC80",
        "waiting": "#FFAB91",
        "resume_interaction": "#90CAF9",
        "finished": "#B0BEC5"
    }

def plot_multimodal_timeline(df, output_path):
    if df.empty: return
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True, gridspec_kw={'height_ratios': [1, 2, 1]})
    fig.suptitle(f"Representative Multimodal Timeline (Trial {df['trial_id'].iloc[0]})", fontsize=16)
    
    t = df['elapsed_time_ms'] / 1000.0
    colors = _get_state_colors()
    
    # 1. Audio State
    ax0 = axes[0]
    ax0.set_title("Audio Event")
    audio_states = df['audio_state'].map({'playing': 1, 'paused': 0.5, 'idle': 0})
    ax0.fill_between(t, 0, audio_states, step='post', color='teal', alpha=0.6)
    ax0.set_yticks([0, 0.5, 1])
    ax0.set_yticklabels(['idle', 'paused', 'playing'])
    
    # 2. Perception (MediaPipe smoothed + VLM markers)
    ax1 = axes[1]
    ax1.set_title("Geometric vs Semantic Perception")
    
    # Smoothed mediapipe
    mp_smoothed = df['mediapipe_is_looking'].rolling(window=5, center=True).mean()
    ax1.plot(t, mp_smoothed, color='gray', alpha=0.5, label='MediaPipe (Looking)')
    
    # VLM targets as distinct markers
    vlm_map = {'robot': 3, 'phone': 2, 'elsewhere': 1}
    vlm_df = df[df['vlm_raw_response'].notna() & (df['vlm_raw_response'] != "")]
    vlm_df = vlm_df.loc[vlm_df['vlm_raw_response'].shift() != vlm_df['vlm_raw_response']]
    
    if not vlm_df.empty:
        vlm_t = vlm_df['elapsed_time_ms'] / 1000.0
        vlm_y = vlm_df['vlm_attention_target'].map(vlm_map)
        scatter = ax1.scatter(vlm_t, vlm_y, c=vlm_y, cmap='plasma', s=50, marker='D', label='VLM Target')
        ax1.set_yticks(list(vlm_map.values()))
        ax1.set_yticklabels(list(vlm_map.keys()))
        
    # Ambiguous cases
    amb_df = df[df['ambiguous_case'] == True]
    if not amb_df.empty:
        amb_t = amb_df['elapsed_time_ms'] / 1000.0
        ax1.scatter(amb_t, [4.5]*len(amb_t), color='red', marker='x', s=100, label='Ambiguous Case')
        
    ax1.legend(loc='upper right')
    
    # 3. Actuator Response
    ax2 = axes[2]
    ax2.set_title("Actuator Output (neck_pitch)")
    if 'neck_pitch' in df.columns:
        ax2.plot(t, df['neck_pitch'], color='purple')
    ax2.set_xlabel("Time (s)")
    
    # Background bands for states
    for ax in axes:
        prev_state = df['current_state'].iloc[0]
        start_t = t.iloc[0]
        for idx in range(1, len(df)):
            curr_state = df['current_state'].iloc[idx]
            if curr_state != prev_state or idx == len(df) - 1:
                end_t = t.iloc[idx]
                ax.axvspan(start_t, end_t, facecolor=colors.get(prev_state, 'white'), alpha=0.3)
                start_t = end_t
                prev_state = curr_state
                
    # Add vertical lines for critical events if Cond B Scen 2
    critical_transitions = df[df['state_transition'] == True]
    for _, row in critical_transitions.iterrows():
        ct = row['elapsed_time_ms'] / 1000.0
        if row['current_state'] == 'user_distracted':
            for ax in axes: ax.axvline(ct, color='orange', linestyle='--', alpha=0.8)
        elif row['current_state'] == 'waiting':
            for ax in axes: ax.axvline(ct, color='red', linestyle='--', alpha=0.8)
        elif row['current_state'] == 'resume_interaction':
            for ax in axes: ax.axvline(ct, color='blue', linestyle='--', alpha=0.8)
            
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_latency_breakdown(latency_df, output_path):
    if latency_df.empty: return
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=latency_df, x='event_type', y='mean_ms', hue='condition', palette='muted')
    plt.title("Latency Breakdown (Cond B / Scen 2)")
    plt.ylabel("Latency (ms)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_mediapipe_vlm_matrix(df, output_path):
    if df.empty or 'vlm_raw_response' not in df.columns: return
    
    vlm_df = df[df['vlm_raw_response'].notna() & (df['vlm_raw_response'] != "")]
    vlm_df = vlm_df.loc[vlm_df['vlm_raw_response'].shift() != vlm_df['vlm_raw_response']]
    
    if vlm_df.empty: return
    
    mp_cats = ['looking', 'not_looking', 'no_face']
    vlm_cats = ['robot', 'phone', 'elsewhere']
    
    # Filter only valid VLM targets
    vlm_df = vlm_df[vlm_df['vlm_attention_target'].isin(vlm_cats)]
    
    matrix = pd.crosstab(
        pd.Categorical(vlm_df['mediapipe_category'], categories=mp_cats),
        pd.Categorical(vlm_df['vlm_attention_target'], categories=vlm_cats),
        dropna=False
    )
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title("MediaPipe vs VLM Perception Matrix")
    plt.xlabel("VLM Attention Target")
    plt.ylabel("MediaPipe Geometric Estimate")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_actuator_aligned(df, output_path):
    if df.empty or 'current_state' not in df.columns: return
    
    actuators = ['neck_pitch', 'upper_eyelids']
    cols_to_use = [c for c in actuators if c in df.columns and df[c].std() >= 1.0]
    
    if not cols_to_use: return
    
    events = [
        ("user_distracted", "waiting", "Pause Triggered"),
        ("waiting", "resume_interaction", "Resume Triggered")
    ]
    
    fig, axes = plt.subplots(1, len(events), figsize=(12, 5), sharey=False)
    if len(events) == 1: axes = [axes]
    
    for ax, (src, tgt, title) in zip(axes, events):
        t_zero_idx = df[(df['previous_state'] == src) & (df['current_state'] == tgt) & (df['state_transition'] == True)].index
        
        for act in cols_to_use:
            all_curves = []
            time_grid = np.linspace(-2.0, 4.0, 100) # -2s to +4s
            
            for idx in t_zero_idx:
                t0 = df.loc[idx, 'elapsed_time_ms']
                w_df = df[(df['elapsed_time_ms'] >= t0 - 2000) & (df['elapsed_time_ms'] <= t0 + 4000)]
                if len(w_df) > 5:
                    rel_t = (w_df['elapsed_time_ms'] - t0) / 1000.0
                    interp_y = np.interp(time_grid, rel_t, w_df[act])
                    all_curves.append(interp_y)
                    
            if all_curves:
                mean_curve = np.mean(all_curves, axis=0)
                std_curve = np.std(all_curves, axis=0)
                line = ax.plot(time_grid, mean_curve, label=act)[0]
                ax.fill_between(time_grid, mean_curve - std_curve, mean_curve + std_curve, alpha=0.2, color=line.get_color())
                
        ax.set_title(title)
        ax.set_xlabel("Time relative to event (s)")
        ax.set_xlim([-2.0, 4.0])
        ax.axvline(0, color='red', linestyle='--')
        ax.legend()
        
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_ambiguous_cases(df, logs_dir, output_path):
    # Find up to 4 ambiguous cases
    amb_df = df[df['ambiguous_case'] == True].head(4)
    
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()
    
    count = 0
    if not amb_df.empty:
        for idx, row in amb_df.iterrows():
            img_path = row.get('snapshot_path', '')
            if pd.notna(img_path) and os.path.exists(img_path):
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    axes[count].imshow(img)
                    axes[count].axis('off')
                    
                    title = f"State: {row['current_state']}\nMP: {'Looking' if row['mediapipe_is_looking'] else 'Not Looking'}\nVLM: {row['vlm_attention_target']} (Conf: {row['vlm_confidence']})"
                    axes[count].set_title(title, fontsize=9)
                    count += 1
    
    # If no images found or no ambiguous cases, render text
    if count == 0:
        fig.clf()
        plt.figure(figsize=(8, 4))
        plt.text(0.5, 0.5, "No ambiguous cases found in current dataset.", 
                 horizontalalignment='center', verticalalignment='center', fontsize=14)
        plt.axis('off')
        plt.savefig(output_path, dpi=300)
        plt.close()
        return
        
    # Hide unused axes
    for i in range(count, 4):
        axes[i].axis('off')
        
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_3d_attention_space(df, output_png, output_html):
    """
    Generates an exploratory 3D visualization of the MediaPipe head pose over time.
    Uses Plotly for interactive HTML. Due to environment issues with Matplotlib 3D 
    and Kaleido, it falls back to a 2D Matplotlib representation for the PNG.
    """
    if df.empty: return
    
    req_cols = ['mediapipe_yaw', 'mediapipe_pitch', 'elapsed_time_ms', 'current_state']
    missing = [c for c in req_cols if c not in df.columns]
    if missing:
        print(f"[Warning] Missing columns {missing} for 3D plot. Skipping 3D attention space plot.")
        return
        
    t = df['elapsed_time_ms'] / 1000.0
    x = df['mediapipe_yaw']
    y = df['mediapipe_pitch']
    state = df['current_state']
    
    colors = _get_state_colors()
    c_mapped = state.map(lambda s: colors.get(s, '#000000'))
    
    # Static Matplotlib 2D Plot (Fallback due to broken 3D projection)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111)
    
    ax.scatter(x, y, c=c_mapped, marker='o', s=10, alpha=0.5, label='Normal frames')
    
    if 'ambiguous_case' in df.columns:
        amb_df = df[df['ambiguous_case'] == True]
        if not amb_df.empty:
            ax.scatter(amb_df['mediapipe_yaw'], 
                       amb_df['mediapipe_pitch'], 
                       c='red', marker='X', s=100, label='Ambiguous Case')
                       
    ax.set_xlabel('Yaw (degrees)')
    ax.set_ylabel('Pitch (degrees)')
    ax.set_title(f"2D Head Pose Attention Space (Trial {df['trial_id'].iloc[0]})")
    
    from matplotlib.lines import Line2D
    legend_elements = [Line2D([0], [0], marker='o', color='w', label=s, markerfacecolor=c, markersize=8) for s, c in colors.items() if s in state.unique()]
    if 'ambiguous_case' in df.columns and not amb_df.empty:
        legend_elements.append(Line2D([0], [0], marker='X', color='w', label='Ambiguous Case', markerfacecolor='red', markersize=10))
        
    ax.legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.05, 1))
    plt.tight_layout()
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close()

    try:
        import plotly.express as px
        import plotly.graph_objects as go
        
        fig_html = px.scatter_3d(
            df, x='mediapipe_yaw', y='elapsed_time_ms', z='mediapipe_pitch',
            color='current_state', color_discrete_map=colors,
            opacity=0.5, size_max=5, title=f"3D Head Pose Attention Space (Trial {df['trial_id'].iloc[0]})",
            labels={'elapsed_time_ms': 'Time (ms)', 'mediapipe_yaw': 'Yaw (deg)', 'mediapipe_pitch': 'Pitch (deg)'}
        )
        fig_html.update_traces(marker=dict(size=3))
        
        if 'ambiguous_case' in df.columns:
            amb_df = df[df['ambiguous_case'] == True]
            if not amb_df.empty:
                fig_html.add_trace(go.Scatter3d(
                    x=amb_df['mediapipe_yaw'], y=amb_df['elapsed_time_ms'], z=amb_df['mediapipe_pitch'],
                    mode='markers', marker=dict(size=8, color='red', symbol='cross'),
                    name='Ambiguous Case'
                ))
                
        fig_html.write_html(output_html)
            
    except ImportError:
        print("[Warning] plotly not installed. Skipping interactive HTML 3D plot generation.")

def plot_mediapipe_vlm_timing_comparison(timing_df, output_path):
    if timing_df.empty: return
    
    df = timing_df.copy()
    
    plt.figure(figsize=(10, 6))
    
    # Simple bar chart comparing mean frequency
    mp_mean = df['mediapipe_effective_fps_mean'].mean()
    vlm_mean = df['vlm_effective_hz'].mean()
    
    plt.bar(['MediaPipe (Geometric)', 'VLM (Semantic)'], [mp_mean, vlm_mean], color=['gray', 'blue'], alpha=0.7)
    plt.title("Frequency Comparison: MediaPipe vs VLM")
    plt.ylabel("Frequency (Hz)")
    
    # Add exact values on top of bars
    plt.text(0, mp_mean, f"{mp_mean:.1f} Hz", ha='center', va='bottom', fontweight='bold')
    plt.text(1, vlm_mean, f"{vlm_mean:.2f} Hz", ha='center', va='bottom', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_representative_multimodal_timeline_paper(df, output_path):
    if df.empty: return
    
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True, gridspec_kw={'height_ratios': [1, 1.5, 1.5]})
    
    t = df['elapsed_time_ms'] / 1000.0
    colors = _get_state_colors()
    
    # 1. Audio State
    ax0 = axes[0]
    ax0.set_title("Audio Activity", fontsize=12)
    audio_states = df['audio_state'].map({'playing': 1, 'paused': 0, 'idle': 0})
    ax0.fill_between(t, 0, audio_states, step='post', color='teal', alpha=0.6)
    ax0.set_yticks([0, 1])
    ax0.set_yticklabels(['idle/paused', 'playing'])
    
    # 2. Perception (MediaPipe smoothed + VLM markers)
    ax1 = axes[1]
    ax1.set_title("Geometric vs Semantic Perception", fontsize=12)
    
    # Smoothed mediapipe looking
    mp_smoothed = df['mediapipe_is_looking'].rolling(window=10, center=True).mean()
    ax1.plot(t, mp_smoothed, color='gray', alpha=0.6, linewidth=2, label='MediaPipe (Looking)')
    
    # VLM targets as distinct markers (ONLY robot, phone, elsewhere)
    vlm_map = {'robot': 1, 'phone': 0.5, 'elsewhere': 0}
    vlm_df = df[df['vlm_raw_response'].notna() & (df['vlm_raw_response'] != "")]
    vlm_df = vlm_df.loc[vlm_df['vlm_raw_response'].shift() != vlm_df['vlm_raw_response']]
    vlm_df = vlm_df[vlm_df['vlm_attention_target'].isin(vlm_map.keys())]
    
    if not vlm_df.empty:
        vlm_t = vlm_df['elapsed_time_ms'] / 1000.0
        vlm_y = vlm_df['vlm_attention_target'].map(vlm_map)
        ax1.scatter(vlm_t, vlm_y, c=vlm_y, cmap='viridis', s=60, marker='o', edgecolors='k', label='VLM Target')
        ax1.set_yticks(list(vlm_map.values()))
        ax1.set_yticklabels(list(vlm_map.keys()))
        
    ax1.legend(loc='upper right')
    
    # 3. Actuator Response
    ax2 = axes[2]
    ax2.set_title("Expressive Actuation", fontsize=12)
    if 'neck_pitch' in df.columns:
        ax2.plot(t, df['neck_pitch'], color='purple', linewidth=2, label='Neck Pitch')
    if 'upper_eyelids' in df.columns:
        ax2.plot(t, df['upper_eyelids'], color='green', linewidth=2, linestyle='--', label='Upper Eyelids')
    ax2.set_xlabel("Time (s)", fontsize=12)
    ax2.legend(loc='upper right')
    
    # Background bands for states (smooth transitions)
    for ax in axes:
        prev_state = df['current_state'].iloc[0]
        start_t = t.iloc[0]
        for idx in range(1, len(df)):
            curr_state = df['current_state'].iloc[idx]
            if curr_state != prev_state or idx == len(df) - 1:
                end_t = t.iloc[idx]
                ax.axvspan(start_t, end_t, facecolor=colors.get(prev_state, 'white'), alpha=0.2)
                start_t = end_t
                prev_state = curr_state
                
    # Add vertical lines only for main events
    critical_transitions = df[df['state_transition'] == True]
    main_states = ['person_detected', 'attention_detected', 'user_distracted', 'resume_interaction']
    for _, row in critical_transitions.iterrows():
        if row['current_state'] in main_states:
            ct = row['elapsed_time_ms'] / 1000.0
            for ax in axes: ax.axvline(ct, color='black', linestyle=':', alpha=0.5)
            
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
