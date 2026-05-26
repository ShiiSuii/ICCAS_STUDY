import pandas as pd
import numpy as np

def get_protocol_validation(df):
    """
    Validates if each trial followed the expected state sequence based on condition and scenario.
    """
    if df.empty or 'trial_id' not in df.columns or 'current_state' not in df.columns:
        return pd.DataFrame()
        
    EXPECTED_SEQUENCES = {
        ("A", "1"): ["sleeping", "person_detected", "attention_detected", "interacting", "finished", "sleeping"],
        ("A", "2"): ["sleeping", "person_detected", "attention_detected", "interacting", "finished", "sleeping"],
        ("B", "1"): ["sleeping", "person_detected", "attention_detected", "interacting", "finished", "sleeping"],
        ("B", "2"): ["sleeping", "person_detected", "attention_detected", "interacting", "user_distracted", "waiting", "resume_interaction", "interacting", "finished", "sleeping"]
    }
    
    results = []
    trials = df['trial_id'].unique()
    for trial in trials:
        trial_df = df[df['trial_id'] == trial]
        if trial_df.empty: continue
            
        cond = trial_df['condition'].iloc[0]
        scen = str(trial_df['scenario'].iloc[0])
        part_id = trial_df['participant_id'].iloc[0] if 'participant_id' in trial_df.columns else "unknown"
        
        # Collapse contiguous duplicate states
        seq = trial_df['current_state'].loc[trial_df['current_state'].shift() != trial_df['current_state']].tolist()
        expected_seq = EXPECTED_SEQUENCES.get((cond, scen), [])
        
        seq_str = " -> ".join(seq)
        expected_seq_str = " -> ".join(expected_seq)
        
        # Simple longest common subsequence logic could go here, but for simplicity we check set differences
        missing = len(set(expected_seq) - set(seq))
        spurious = len(seq) - len(expected_seq) if len(seq) > len(expected_seq) else 0
        
        # Check if they are exactly identical
        sequence_valid = (seq == expected_seq)
        
        # A simple accuracy: length of intersection / expected length
        common_len = len([x for x in expected_seq if x in seq])
        transition_accuracy = round(common_len / len(expected_seq) if expected_seq else 0.0, 2)
        
        notes = "Perfect match" if sequence_valid else "Deviations found"
        
        results.append({
            'trial_id': trial,
            'participant_id': part_id,
            'condition': cond,
            'scenario': scen,
            'expected_sequence': expected_seq_str,
            'observed_sequence': seq_str,
            'sequence_valid': sequence_valid,
            'missing_transitions': missing,
            'extra_transitions': max(0, spurious),
            'transition_accuracy': transition_accuracy,
            'notes': notes
        })
        
    return pd.DataFrame(results)

def get_latency_summary(df):
    """
    Calculates detection latency, action latency, and total latency correctly using definitions:
    t_event: human action begins (e.g. mediapipe_is_looking becomes False)
    t_state: machine transitions state (e.g. user_distracted)
    t_reaction: robot reacts physically/audibly (e.g. waiting / audio pauses)
    """
    if df.empty or 'current_state' not in df.columns or 'elapsed_time_ms' not in df.columns:
        return pd.DataFrame()
        
    results = []
    trials = df['trial_id'].unique()
    
    for trial in trials:
        trial_df = df[df['trial_id'] == trial]
        cond = trial_df['condition'].iloc[0]
        scen = str(trial_df['scenario'].iloc[0])
        
        # We only calculate latencies for Cond B / Scen 2 distraction flow
        if cond == "B" and scen == "2":
            # 1. Detection Latency
            # t_event: first frame of continuous distraction during interacting
            interacting_df = trial_df[trial_df['current_state'] == 'interacting']
            if not interacting_df.empty:
                # Find when they stopped looking
                distraction_start_idx = interacting_df[interacting_df['mediapipe_is_looking'] == False].index.min()
                
                # t_state: transition to user_distracted
                distracted_state_idx = trial_df[(trial_df['current_state'] == 'user_distracted') & (trial_df['state_transition'] == True)].index.min()
                
                # t_reaction: transition to waiting (audio pause / relax posture)
                waiting_state_idx = trial_df[(trial_df['current_state'] == 'waiting') & (trial_df['state_transition'] == True)].index.min()
                
                if pd.notna(distraction_start_idx) and pd.notna(distracted_state_idx):
                    t_event = trial_df.loc[distraction_start_idx, 'elapsed_time_ms']
                    t_state = trial_df.loc[distracted_state_idx, 'elapsed_time_ms']
                    
                    if t_state >= t_event:
                        l_det = t_state - t_event
                        results.append({
                            'condition': cond, 'scenario': scen, 'trial_id': trial,
                            'event_type': 'detection_latency', 'latency_ms': l_det
                        })
                        
                        if pd.notna(waiting_state_idx):
                            t_reaction = trial_df.loc[waiting_state_idx, 'elapsed_time_ms']
                            if t_reaction >= t_state:
                                l_act = t_reaction - t_state
                                results.append({
                                    'condition': cond, 'scenario': scen, 'trial_id': trial,
                                    'event_type': 'action_latency', 'latency_ms': l_act
                                })
                                results.append({
                                    'condition': cond, 'scenario': scen, 'trial_id': trial,
                                    'event_type': 'total_latency', 'latency_ms': t_reaction - t_event
                                })

    if not results:
        return pd.DataFrame()
        
    res_df = pd.DataFrame(results)
    
    # Aggregate
    agg_df = res_df.groupby(['condition', 'scenario', 'event_type'])['latency_ms'].agg(
        mean_ms=lambda x: round(x.mean(), 1), 
        std_ms=lambda x: round(x.std(), 1), 
        median_ms=lambda x: round(x.median(), 1), 
        min_ms='min', max_ms='max'
    ).reset_index()
    
    return agg_df

def get_vlm_contribution(df):
    """
    Computes rigorous VLM statistics tracking phone_detection, elsewhere_detection,
    low_confidence, parse_success, ambiguous_cases, etc.
    """
    if df.empty or 'vlm_request_id' not in df.columns:
        return pd.DataFrame()
        
    vlm_df = df[df['vlm_request_id'].notna() & (df['vlm_request_id'] != "")]
    vlm_df = vlm_df.drop_duplicates(subset=['vlm_request_id'], keep='last')
    
    results = []
    trials = df['trial_id'].unique() # Need to loop over all trials, even if vlm_df is empty for some
    
    for trial in trials:
        trial_df = vlm_df[vlm_df['trial_id'] == trial]
        full_trial_df = df[df['trial_id'] == trial]
        
        cond = full_trial_df['condition'].iloc[0]
        scen = str(full_trial_df['scenario'].iloc[0])
        
        total_req = len(trial_df)
        
        parse_success_rate = trial_df['vlm_parse_success'].mean() if total_req > 0 else 0
        mean_lat = trial_df['vlm_latency_ms'].mean() if total_req > 0 else 0
        
        agreement_rate = trial_df['mediapipe_vlm_agreement'].mean() if total_req > 0 and 'mediapipe_vlm_agreement' in trial_df.columns else 0
        
        # New Text Analysis Metrics
        non_empty = trial_df['vlm_scene_summary'].notna() & (trial_df['vlm_scene_summary'] != "")
        non_empty_count = non_empty.sum()
        non_empty_summary_rate = non_empty_count / total_req if total_req > 0 else 0
        
        # Define generic as very short summaries
        generic_mask = non_empty & (trial_df['vlm_scene_summary'].str.len() < 25)
        generic_summary_rate = generic_mask.sum() / non_empty_count if non_empty_count > 0 else 0
        
        def is_consistent(row):
            if not isinstance(row.get('vlm_scene_summary'), str): return False
            s = row['vlm_scene_summary'].lower()
            label = str(row.get('vlm_attention_target', '')).lower()
            if label == 'phone': return any(k in s for k in ['phone', 'cellphone', 'mobile', 'device', 'holding', 'hand'])
            if label == 'robot': return any(k in s for k in ['robot', 'camera', 'looking', 'forward', 'attention', 'interacting', 'direct', 'straight'])
            if label == 'elsewhere': return any(k in s for k in ['away', 'side', 'down', 'elsewhere', 'not looking', 'distracted', 'off', 'around'])
            return False
            
        consistent_count = trial_df.apply(is_consistent, axis=1).sum() if total_req > 0 else 0
        summary_label_consistency_rate = consistent_count / non_empty_count if non_empty_count > 0 else 0
        
        phone_kw = trial_df['vlm_scene_summary'].astype(str).str.lower().str.contains('phone|cellphone|mobile|device', regex=True).sum() if total_req > 0 else 0
        robot_kw = trial_df['vlm_scene_summary'].astype(str).str.lower().str.contains('robot|camera|forward', regex=True).sum() if total_req > 0 else 0
        elsewhere_kw = trial_df['vlm_scene_summary'].astype(str).str.lower().str.contains('away|side|down|elsewhere', regex=True).sum() if total_req > 0 else 0
        no_person_kw = trial_df['vlm_scene_summary'].astype(str).str.lower().str.contains('no person|empty|absent', regex=True).sum() if total_req > 0 else 0
        
        ambiguous_case_count = full_trial_df['ambiguous_case'].sum() if 'ambiguous_case' in full_trial_df.columns else 0
        ambiguous_case_rate = ambiguous_case_count / len(full_trial_df) if len(full_trial_df) > 0 else 0
        
        semantic_support_count = full_trial_df['semantic_support'].sum() if 'semantic_support' in full_trial_df.columns else 0
        semantic_support_rate = semantic_support_count / len(full_trial_df) if len(full_trial_df) > 0 else 0
        
        phone_count = (trial_df['vlm_attention_target'] == 'phone').sum() if total_req > 0 else 0
        elsewhere_count = (trial_df['vlm_attention_target'] == 'elsewhere').sum() if total_req > 0 else 0
        low_conf_count = (trial_df['vlm_confidence'] == 'low').sum() if total_req > 0 else 0
        
        results.append({
            'condition': cond,
            'scenario': scen,
            'trial_id': trial,
            'total_vlm_samples': total_req,
            'vlm_parse_success_rate': round(parse_success_rate, 3),
            'vlm_mean_latency_ms': round(mean_lat, 1),
            'agreement_rate': round(agreement_rate, 3),
            'ambiguous_case_count': ambiguous_case_count,
            'ambiguous_case_rate': round(ambiguous_case_rate, 4),
            'semantic_support_count': semantic_support_count,
            'semantic_support_rate': round(semantic_support_rate, 4),
            'phone_detection_count': phone_count,
            'elsewhere_detection_count': elsewhere_count,
            'low_confidence_count': low_conf_count,
            'non_empty_summary_rate': round(non_empty_summary_rate, 3),
            'generic_summary_rate': round(generic_summary_rate, 3),
            'summary_label_consistency_rate': round(summary_label_consistency_rate, 3),
            'phone_keyword_count': phone_kw,
            'robot_keyword_count': robot_kw,
            'elsewhere_keyword_count': elsewhere_kw,
            'no_person_keyword_count': no_person_kw
        })
        
    return pd.DataFrame(results)

def get_actuator_response(df):
    """
    Calculates advanced actuator profiling aligned to pause_triggered (-2s to +4s).
    """
    if df.empty or 'current_state' not in df.columns:
        return pd.DataFrame()
        
    actuators = ['neck_pitch', 'upper_eyelids']
    cols_to_use = [c for c in actuators if c in df.columns]
    
    if not cols_to_use:
        return pd.DataFrame()
        
    results = []
    
    def extract_metrics(transition_event, df_source):
        source_state, target_state = transition_event.split(' -> ')
        t_zero_idx = df_source[(df_source['previous_state'] == source_state) & 
                               (df_source['current_state'] == target_state) & 
                               (df_source['state_transition'] == True)].index
        
        metrics = []
        for act in cols_to_use:
            # Check if actuator is informative (variance > 1 degree)
            if df_source[act].std() < 1.0:
                metrics.append({
                    'actuator': act,
                    'event': transition_event,
                    'status': 'non-informative (variance < 1.0)'
                })
                continue
                
            all_baselines = []
            all_peaks = []
            all_settle = []
            
            for idx in t_zero_idx:
                t0 = df_source.loc[idx, 'elapsed_time_ms']
                w_df = df_source[(df_source['elapsed_time_ms'] >= t0 - 2000) & (df_source['elapsed_time_ms'] <= t0 + 4000)]
                if w_df.empty: continue
                
                baseline = w_df[w_df['elapsed_time_ms'] < t0][act].mean()
                peak = w_df[w_df['elapsed_time_ms'] >= t0][act].max() if w_df[w_df['elapsed_time_ms'] >= t0][act].mean() > baseline else w_df[w_df['elapsed_time_ms'] >= t0][act].min()
                
                # Simplified settling time: when it reaches within 5% of final value in window
                final_val = w_df.iloc[-1][act]
                settle_df = w_df[(w_df['elapsed_time_ms'] >= t0) & (abs(w_df[act] - final_val) <= 0.05 * abs(peak - baseline))]
                settle_time = (settle_df['elapsed_time_ms'].min() - t0) if not settle_df.empty else 4000
                
                if pd.notna(baseline) and pd.notna(peak):
                    all_baselines.append(baseline)
                    all_peaks.append(peak)
                    all_settle.append(settle_time)
            
            if all_baselines:
                metrics.append({
                    'actuator': act,
                    'event': transition_event,
                    'status': 'informative',
                    'baseline_mean': round(np.mean(all_baselines), 1),
                    'response_peak': round(np.mean(all_peaks), 1),
                    'response_delta': round(np.mean(all_peaks) - np.mean(all_baselines), 1),
                    'settling_time_ms': round(np.mean(all_settle), 1),
                    'n_events': len(all_baselines)
                })
        return metrics

    results.extend(extract_metrics("user_distracted -> waiting", df))
    results.extend(extract_metrics("waiting -> resume_interaction", df))
    
    return pd.DataFrame(results)

def get_vlm_qualitative_examples(df):
    """
    Selects 4 to 8 representative examples of VLM summaries for qualitative analysis.
    """
    if df.empty or 'vlm_raw_response' not in df.columns:
        return pd.DataFrame()
        
    vlm_df = df[df['vlm_raw_response'].notna() & (df['vlm_raw_response'] != "")]
    vlm_df = vlm_df.loc[vlm_df['vlm_raw_response'].shift() != vlm_df['vlm_raw_response']]
    
    if vlm_df.empty:
        return pd.DataFrame()
        
    # Pick a mix of targets
    samples = []
    
    for target in ['phone', 'robot', 'elsewhere']:
        target_df = vlm_df[vlm_df['vlm_attention_target'] == target]
        if not target_df.empty:
            # Pick up to 2 random examples per category
            samples.append(target_df.sample(min(2, len(target_df))))
            
    if not samples:
        return pd.DataFrame()
        
    sampled_df = pd.concat(samples)
    
    cols = ['trial_id', 'elapsed_time_ms', 'mediapipe_category', 'vlm_attention_target', 
            'vlm_confidence', 'vlm_scene_summary', 'ambiguous_case', 'snapshot_path']
            
    # Filter to only existing cols
    cols = [c for c in cols if c in sampled_df.columns]
    
    return sampled_df[cols]

def get_mediapipe_vlm_matrix_data(df):
    """
    Calculates the exact matrix requested (MediaPipe categories vs VLM targets),
    omitting 'none' or 'unknown'. Computes counts, % total, and % within MP category.
    """
    if df.empty or 'vlm_raw_response' not in df.columns: return pd.DataFrame()
    
    vlm_df = df[df['vlm_raw_response'].notna() & (df['vlm_raw_response'] != "")]
    vlm_df = vlm_df.loc[vlm_df['vlm_raw_response'].shift() != vlm_df['vlm_raw_response']]
    
    vlm_targets = ['robot', 'phone', 'elsewhere']
    mp_cats = ['looking', 'not_looking', 'no_face']
    
    vlm_df = vlm_df[vlm_df['vlm_attention_target'].isin(vlm_targets)]
    
    if vlm_df.empty: return pd.DataFrame()
    
    total_valid = len(vlm_df)
    results = []
    
    for mp_cat in mp_cats:
        mp_df = vlm_df[vlm_df['mediapipe_category'] == mp_cat]
        mp_total = len(mp_df)
        
        for vlm_target in vlm_targets:
            count = len(mp_df[mp_df['vlm_attention_target'] == vlm_target])
            pct_total = round((count / total_valid) * 100, 1) if total_valid > 0 else 0
            pct_within_mp = round((count / mp_total) * 100, 1) if mp_total > 0 else 0
            
            results.append({
                'mediapipe_category': mp_cat,
                'vlm_attention_target': vlm_target,
                'count': count,
                'percentage_total': pct_total,
                'percentage_within_mediapipe_category': pct_within_mp
            })
            
    return pd.DataFrame(results)

def get_perception_timing_comparison(df):
    """
    Compares the high-frequency MediaPipe layer with the low-frequency semantic VLM layer.
    """
    if df.empty: return pd.DataFrame()
    
    results = []
    trials = df['trial_id'].unique()
    
    for trial in trials:
        trial_df = df[df['trial_id'] == trial]
        if trial_df.empty: continue
            
        dur_s = (trial_df['elapsed_time_ms'].max() - trial_df['elapsed_time_ms'].min()) / 1000.0
        if dur_s <= 0: continue
            
        mp_frames = len(trial_df)
        mp_fps = mp_frames / dur_s
        mp_period_ms = 1000.0 / mp_fps if mp_fps > 0 else 0
        
        if 'vlm_raw_response' in trial_df.columns:
            vlm_inferences = trial_df[trial_df['vlm_raw_response'].notna() & (trial_df['vlm_raw_response'] != "")]
            vlm_inferences = vlm_inferences.loc[vlm_inferences['vlm_raw_response'].shift() != vlm_inferences['vlm_raw_response']]
            vlm_reqs = len(vlm_inferences)
            vlm_hz = vlm_reqs / dur_s if dur_s > 0 else 0
            vlm_mean_lat = vlm_inferences['vlm_latency_ms'].mean() if vlm_reqs > 0 else 0
            vlm_std_lat = vlm_inferences['vlm_latency_ms'].std() if vlm_reqs > 1 else 0
            vlm_success = vlm_inferences['vlm_parse_success'].sum() if vlm_reqs > 0 else 0
        else:
            vlm_reqs = 0; vlm_hz = 0; vlm_mean_lat = 0; vlm_std_lat = 0; vlm_success = 0
            
        ratio = mp_fps / vlm_hz if vlm_hz > 0 else 0
        
        results.append({
            'trial_id': trial,
            'total_duration_s': round(dur_s, 2),
            'mediapipe_total_frames': mp_frames,
            'mediapipe_effective_fps_mean': round(mp_fps, 1),
            'mediapipe_effective_period_ms': round(mp_period_ms, 1),
            'vlm_total_requests': vlm_reqs,
            'vlm_successful_requests': vlm_success,
            'vlm_mean_latency_ms': round(vlm_mean_lat, 1),
            'vlm_std_latency_ms': round(vlm_std_lat, 1),
            'vlm_mean_period_s': round(1.0 / vlm_hz, 2) if vlm_hz > 0 else 0,
            'vlm_effective_hz': round(vlm_hz, 2),
            'ratio_mediapipe_to_vlm_frequency': round(ratio, 1)
        })
        
    return pd.DataFrame(results)

def get_interaction_start_validation(df):
    """
    Validates that the trial starts with sleeping -> person_detected -> attention_detected -> interacting.
    """
    if df.empty or 'current_state' not in df.columns: return pd.DataFrame(), pd.DataFrame()
    
    results = []
    trials = df['trial_id'].unique()
    
    for trial in trials:
        trial_df = df[df['trial_id'] == trial]
        if trial_df.empty: continue
            
        cond = trial_df['condition'].iloc[0]
        scen = str(trial_df['scenario'].iloc[0])
        part_id = trial_df['participant_id'].iloc[0] if 'participant_id' in trial_df.columns else "unknown"
        
        seq = trial_df['current_state'].loc[trial_df['current_state'].shift() != trial_df['current_state']].tolist()
        started_in_sleeping = seq[0] == 'sleeping' if seq else False
        person_detected = 'person_detected' in seq
        attention_detected = 'attention_detected' in seq
        interaction_started = 'interacting' in seq
        
        wake_up_triggered = started_in_sleeping and person_detected
        
        # Valid sequence checks if sleeping appears before person_detected before attention before interacting
        valid_start = False
        try:
            i_sleep = seq.index('sleeping')
            i_person = seq.index('person_detected')
            i_att = seq.index('attention_detected')
            i_int = seq.index('interacting')
            if i_sleep < i_person < i_att < i_int:
                valid_start = True
        except ValueError:
            pass
            
        # Get times
        def get_time(state):
            idx = trial_df[(trial_df['current_state'] == state) & (trial_df['state_transition'] == True)].index.min()
            return trial_df.loc[idx, 'elapsed_time_ms'] if pd.notna(idx) else None
            
        t_person = get_time('person_detected')
        t_att = get_time('attention_detected')
        t_int = get_time('interacting')
        
        speech_started = trial_df['audio_event'].eq('PLAYING').any() if 'audio_event' in trial_df.columns else False
        
        results.append({
            'trial_id': trial,
            'participant_id': part_id,
            'condition': cond,
            'scenario': scen,
            'started_in_sleeping': started_in_sleeping,
            'person_detected': person_detected,
            'wake_up_triggered': wake_up_triggered,
            'attention_detected': attention_detected,
            'interaction_started': interaction_started,
            'speech_started': speech_started,
            'valid_start_sequence': valid_start,
            'time_to_person_detected_ms': t_person,
            'time_to_attention_detected_ms': t_att,
            'time_to_interaction_start_ms': t_int,
            'notes': "Perfect start sequence" if valid_start else "Start sequence incomplete or out of order"
        })
        
    res_df = pd.DataFrame(results)
    
    if res_df.empty: return res_df, pd.DataFrame()
    
    summary = [{
        'n_trials': len(res_df),
        'valid_start_sequence_count': res_df['valid_start_sequence'].sum(),
        'valid_start_sequence_rate': res_df['valid_start_sequence'].mean(),
        'person_detected_rate': res_df['person_detected'].mean(),
        'wake_up_success_rate': res_df['wake_up_triggered'].mean(),
        'attention_detected_rate': res_df['attention_detected'].mean(),
        'interaction_started_rate': res_df['interaction_started'].mean(),
        'mean_time_to_person_detected_ms': res_df['time_to_person_detected_ms'].mean(),
        'mean_time_to_attention_detected_ms': res_df['time_to_attention_detected_ms'].mean(),
        'mean_time_to_interaction_start_ms': res_df['time_to_interaction_start_ms'].mean()
    }]
    
    return res_df, pd.DataFrame(summary)
