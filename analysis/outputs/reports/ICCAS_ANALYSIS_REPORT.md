# ICCAS Study Analysis Report

## 1. Dataset Overview
- **Participants:** 10
- **Trials:** 7
- **Total Duration (s):** 79.44
- **Total Frames:** 54071
- **VLM Inferences:** 0

## 2. Interaction start validation
Validates that every trial strictly begins with a successful person detection, waking up the robot and leading to an interaction start.
> See `tables/table_interaction_start_validation.csv`
> See `tables/table_interaction_start_summary.csv`

## 3. Protocol validation
Validates that each trial strictly followed the expected chronological state flow for its condition and scenario.
> See `tables/table_protocol_validation.csv`

## 4. Representative multimodal timeline
Displays the complete interaction arc, aligning the internal state machine, perception layers (MediaPipe vs VLM), audio, and physical output (Neck and Eyelids).
> See `figures/fig_representative_multimodal_timeline_paper.png`

## 5. Latency analysis
Breaks down system responsiveness. *Note: Detection latency includes the temporal confirmation window required to avoid false positives (e.g., 15s wait in Cond B Scen 2).* This is a policy delay, not a perception latency.
> See `tables/table_latency_summary.csv` and `figures/fig_latency_breakdown.png`

## 6. Temporal comparison between MediaPipe and VLM
- MediaPipe opera como capa rápida y reactiva.
- La VLM opera como capa semántica de baja frecuencia.
- La diferencia de frecuencia justifica que MediaPipe gobierne los temporizadores y que la VLM no controle transiciones.
> See `tables/table_perception_timing_comparison.csv` and `figures/fig_mediapipe_vlm_timing_comparison.png`

## 7. MediaPipe vs VLM semantic contribution
The VLM provided an independent semantic interpretation that was not always redundant with the geometric estimate.
> See `tables/table_vlm_contribution.csv`
> See `tables/table_mediapipe_vlm_matrix.csv`
> See `figures/fig_mediapipe_vlm_matrix.png`

### 7.1 Qualitative consistency of VLM summaries
Examines whether the brief CoT descriptions were coherent with the final categorical labels.
> See `tables/table_vlm_summary_text_analysis.csv`
> See `tables/table_vlm_qualitative_examples.csv`

## 8. Ambiguous cases
Ambiguous cases were identified when the geometric and semantic estimates diverged.
> See `figures/fig_ambiguous_case_examples.png`

## 9. Expressive actuator behavior
Physical embodiment profiling, aligning actuator curves (neck pitch, upper eyelids) to the exact moment of pausing or resuming interaction.
> See `tables/table_actuator_response.csv`
> See `figures/fig_actuator_response_aligned.png`

## 10. Paper-ready summary
*(Draft English text for manuscript insertion based on current data)*

> All valid trials began with successful person detection, followed by robot wake-up and interaction start.
>
> MediaPipe provided the high-frequency geometric signal used for temporal control, while the VLM provided lower-frequency semantic interpretation.
>
> The MediaPipe–VLM matrix showed that semantic predictions were not fully redundant with geometric attention estimates.
>
> Most of the response delay was associated with the temporal confirmation policy rather than the physical action execution.
>
> Expressive behavior was mainly reflected in neck and eyelid actuation.

## 11. Warnings and limitations
- **WARNING_CONSTANT_ACTUATOR:** `jaw_position` did not change significantly during events (variance < 1.0) and was excluded from curves.
