# Estudio ICCAS: Arquitectura, Metodología y Protocolo Experimental

Este documento técnico sirve como base metodológica para el paper y como guía operativa exacta para ejecutar las sesiones de interacción humano-robot. Describe el rol específico de la fusión sensorial (MediaPipe + VLM), el protocolo paso a paso y los requisitos estrictos de registro de datos para la publicación de resultados.

---

### Comandos Rápidos (Quick Start)

**1. Correr el Experimento (Interfaz y Control del Robot):**
```bash
python3 main.py
```

**2. Procesar los Datos y Generar Resultados:**
```bash
python3 analysis/analyze_iccas_logs.py --logs_dir logs --output_dir analysis/outputs
```

---

## 1. Arquitectura General del Sistema

El sistema opera bajo un bucle principal asíncrono (`main.py`) que coordina módulos independientes:
*   **Percepción Rápida:** `vision.py` (MediaPipe).
*   **Percepción Semántica:** `vlm_worker.py` (Ollama/Llava-Phi3).
*   **Cerebro Central:** `state_machine.py` (Máquina de estados finitos).
*   **Motor Físico:** `robot_control.py` (Comunicación Serial con Arduino a 50Hz).
*   **Motor de Audio:** `speech.py` (gTTS + Pygame, sistema dual-channel para pausas perfectas sin pérdida de posición).
*   **Registro de Datos:** `logger.py` (CSV frame a frame y resumen JSON).

### 1.1 Optimizaciones y Preparación Inicial (Warm-up)
Para asegurar que el ensayo se ejecute sin latencias artificiales, el sistema implementa una carga previa estricta antes de iniciar la interacción real:
*   **Audio Caché:** `speech.py` genera los audios TTS mediante Google Translator en la primera ejecución y los guarda en la carpeta local `audio/`. En los siguientes ensayos los carga instantáneamente del disco.
*   **VLM Auto-Load:** `vlm_worker.py` verifica automáticamente que el servicio Ollama esté encendido y envía un prompt de *warm-up* en segundo plano. Esto asegura que el modelo **Llava-Phi3** se traslade a la RAM/VRAM *antes* de que el participante ingrese a la sala, logrando que la inferencia situacional sea estable y de alta velocidad (acelerada por GPU). El sistema redimensiona automáticamente los frames a **336x336**, resolución nativa del encoder de visión, para prevenir errores de memoria (HTTP 500) y optimizar la latencia.

---

## 2. Fusión Sensorial: MediaPipe + VLM

La inteligencia situacional del robot se basa en la integración de dos sistemas complementarios, cuya dinámica es el eje de la evaluación en este estudio.

### MediaPipe (El Motor Temporal y Reactivo)
*   Es un sistema de percepción puramente geométrico, rápido (30 FPS) y continuo.
*   Calcula en tiempo real la pose de la cabeza (Pitch, Yaw, Roll) y estima la atención visual (`is_looking`) mediante umbrales angulares duros.

### VLM (Independent Semantic Observer)
La VLM se implementa mediante Llava-Phi3 ejecutado localmente con Ollama. Su función es actuar como un Independent Semantic Observer. A diferencia de versiones anteriores, la VLM no recibe el estado interno del robot, ni las salidas de MediaPipe, ni imágenes anotadas con overlays. La entrada de la VLM es únicamente un frame limpio capturado desde la cámara ubicada en la cabeza del robot. De esta manera, la VLM proporciona una interpretación semántica independiente de la escena, permitiendo comparar la estimación geométrica de atención basada en MediaPipe con una interpretación contextual visual desacoplada.

This design enables a decoupled semantic comparison between geometric attention estimation and contextual visual interpretation.

#### Estructura de Salida del VLM (Ultra-Lean Prompt v5.2)
El sistema utiliza un **Ultra-Lean Prompt** optimizado para **Llava-Phi3**, implementando una estrategia de **Chain-of-Thought (CoT)**. A diferencia de prompts tradicionales, este obliga al modelo a describir la acción antes de clasificarla para garantizar la coherencia lógica entre la descripción y la etiqueta de atención.

```json
{
  "scene_summary": "one short sentence describing the person's action",
  "person_present": true or false,
  "attention_target": "robot/phone/elsewhere/none",
  "confidence": "low/medium/high"
}
```

*   **Estrategia de Razonamiento (CoT):** El modelo debe verbalizar el resumen de la escena *antes* de decidir el `attention_target`. Esto reduce drásticamente las contradicciones (ej: describir que el usuario mira el celular pero marcar "robot").
*   **attention_target = robot:** Persona enfrentando directamente la cámara y manteniendo contacto visual con el robot.
*   **attention_target = phone:** Smartphone claramente visible y en uso. El sistema aplica una regla de exclusión estricta: si no hay un dispositivo físico visible, no se marca "phone".
*   **attention_target = elsewhere:** Persona mirando hacia abajo (manos, escritorio) o hacia los lados sin un celular visible.
*   **Aislamiento Visual y Estabilidad:** El VLM recibe solamente un **frame limpio (raw)** redimensionado a **336x336 píxeles**. Esta resolución es la nativa de **Llava-Phi3**, garantizando estabilidad en hardware con 4GB de VRAM y eliminando errores de desbordamiento de memoria.

### Regla Operativa de Fusión (Decision Policy)
Para garantizar la estabilidad del sistema, la toma de decisiones sigue estas reglas estrictas:
1.  **Gobernanza Temporal:** MediaPipe inicia los temporizadores (distracción, recuperación) y gobierna la línea temporal principal.
2.  **Límite de Acción del VLM:** La VLM **nunca** dispara por sí sola una transición de estado. Su rol es exclusivamente complementar, validar o desambiguar la información temporal.
3.  **Apoyo Semántico (Condición B):** Si el participante se distrae y el VLM detecta `"phone"` o `"elsewhere"`, esta clasificación sirve como apoyo semántico fuerte para justificar de cara al análisis el paso al estado `waiting`.
4.  **Casos Ambiguos (`ambiguous_case`):** Si las inferencias de MediaPipe y el VLM discrepan (ej. MediaPipe asume atención por el ángulo de la cabeza, pero VLM detecta que mira un celular), se marca un flag de `ambiguous_case` en el log. En estos eventos, la transición sigue bajo la lógica temporal de la máquina de estados. Este registro no es un error de sistema, sino un hallazgo empírico central para el estudio empírico de modelos multimodales.

---

## 3. Protocolo Experimental (Secuencia Operacional Exacta)

Este protocolo es la receta operativa para asegurar la consistencia metodológica a lo largo de todos los *trials* con los participantes.

*   **Condición A (Baseline):** Robot reactivo a presencia, no reactivo a pérdida de atención.
*   **Condición B (Social-Aware):** Robot reactivo a distracción (pausa y espera).

### Secuencia Paso a Paso

1.  **Inicio del Trial:** 
    *   El investigador ejecuta `main.py`, configura el `Subject ID`, la Condición y el Escenario.
    *   Presiona **START EXPERIMENT**.
    *   El robot asume la postura pasiva `sleeping`.
2.  **Detección:**
    *   El participante ingresa a la zona de interacción.
    *   `vision.py` detecta un rostro. La máquina de estados pasa a `person_detected`.
    *   El robot levanta la cabeza, abre los ojos, parpadea y dice: *"Hola. Estoy listo para conversar."* (Apertura).
3.  **Confirmación de Atención:**
    *   El participante mira hacia el rostro del robot.
    *   Tras 0.8s de mirada sostenida, la máquina de estados pasa a `attention_detected`.
    *   El robot dice: *"Te escucho."* (Disponibilidad).
4.  **Trigger de Interacción:**
    *   El participante pregunta verbalmente: *"Buen día. ¿Podés explicarme brevemente qué es la inteligencia artificial?"*.
    *   **Acción del Investigador:** Al terminar la pregunta, presiona la tecla **'Espacio'** (Space) en la UI.
    *   El sistema pasa a estado `interacting` y el robot inicia su explicación sobre IA (Respuesta Principal).
### Secuencia Operacional por Caso (A1, A2, B1, B2)

Para asegurar la rigurosidad, a continuación se detalla exactamente lo que debe ocurrir en cada una de las 4 variantes del estudio. En todos los casos, el trial inicia con el robot en `sleeping`, detectando un rostro ("Hola..."), confirmando atención ("Te escucho"), y esperando a que el investigador presione **ESPACIO** para iniciar la respuesta.

#### Caso A1 (Condición A - Escenario 1): Baseline sin distracción
*   **Acción del Participante:** Mantiene contacto visual constante con el robot durante toda la respuesta.
*   **Comportamiento Esperado:** El robot da su explicación completa sin interrupciones. Al finalizar dice *"Eso es, de forma breve, la inteligencia artificial"*.

#### Caso A2 (Condición A - Escenario 2): Baseline con distracción ignorada
*   **Acción del Participante:** A mitad de la explicación, saca su celular y lo mira (pierde atención visual).
*   **Comportamiento Esperado:** El robot **IGNORA** la distracción. Continúa hablando su explicación hasta el final sin detenerse. Nunca entra en estado de espera.

#### Caso B1 (Condición B - Escenario 1): Social-Aware sin distracción
*   **Acción del Participante:** Mantiene contacto visual constante.
*   **Comportamiento Esperado:** Idéntico al Caso A1. El robot completa su respuesta sin pausas, demostrando ausencia de falsos positivos en el detector de atención.

#### Caso B2 (Condición B - Escenario 2): Social-Aware con distracción y recuperación
*   **Acción del Participante:** A mitad de la explicación, saca su celular y lo mira.
*   **Comportamiento Esperado (Pausa):** Tras 2.0s de pérdida de mirada, el robot detiene **inmediatamente** su explicación principal, reproduce *"Te espero. Cuando termines, continúo"* y entra en estado de espera (`waiting`).
*   **Acción de Recuperación:** El participante vuelve a mirar al robot antes de que pasen 15 segundos.
*   **Comportamiento Esperado (Reanudación):** Tras 0.8s de reconexión visual, el robot dice *"Continúo"*, parpadea, y reanuda su explicación principal desde el milisegundo exacto donde se pausó.
*   *Nota (Desengagement):* Si en estado de espera el participante tarda más de 15.0 segundos en volver a mirarlo, el robot dice *"Vuelvo a descansar..."* y finaliza la sesión regresando a `sleeping`.

9.  **Cierre del Trial (Común a todos los casos):**
    *   Finalizada la interacción normal y el Cierre de audio, el participante abandona la escena.
    *   Tras 4.5s de ausencia de rostro, la máquina de estados pasa a `finished`.
    *   El robot dice *"Hasta luego"* (Despedida) y regresa a su postura de descanso (`sleeping`). El investigador detiene el log.

---

## 4. Registro de Datos (Requisitos para el Paper)

Para garantizar la rigurosidad científica, el sistema efectúa un *data logging* exhaustivo, obligatorio para la redacción de los resultados.

### A. Archivo CSV (Frame-a-Frame)
Se registra a la máxima frecuencia posible (~30Hz), conteniendo obligatoriamente:
*   `timestamp` y `elapsed_time_ms`.
*   `trial_id`, `participant_id`, `condition`, `scenario`.
*   `expected_state`, `current_state`, `previous_state`, `state_transition` (Booleano).
*   `source_of_decision` (MediaPipe, VLM, timer, experimenter) y `ambiguous_case`.
*   `mediapipe_is_looking`, `mediapipe_pitch`, `mediapipe_yaw`.
*   `vlm_person_present`, `vlm_attention_target`, `vlm_confidence`, `vlm_scene_summary`.
*   `vlm_prompt_version`, `vlm_model_name`, `vlm_temperature`, `vlm_prompt_hash`.
*   `vlm_parse_success`, `vlm_latency_ms`, `vlm_raw_response`, `vlm_error_message`.
*   `audio_state`, `audio_clip_name`, `audio_position_ms`, `audio_event`.
*   `neck_pitch`, `neck_pan`, `upper_eyelids`, `lower_eyelids`, `jaw_position`.
*   `motor_command_count`, `event_note`, `snapshot_path`.

### B. Archivo JSON (Resumen del Trial)
Registra las variables macro del ensayo para el cálculo de estadísticas:
*   `condition`, `scenario`, `trial_id`.
*   `person_detected_time`, `attention_detected_time`.
*   `speech_start_time`.
*   `distraction_detected_time`, `pause_triggered_time`.
*   `attention_recovered_time`, `resume_triggered_time`.
*   `mean_detection_latency_ms`, `mean_action_latency_ms`.
*   `state_sequence`.
*   `number_of_state_transitions`.
*   `number_of_attention_losses`.
*   `number_of_resumes`.
*   `motor_commands_count`.
*   Conteo de `ambiguous_cases_count`.

### C. Snapshots y Eventos Críticos
Se guarda una imagen JPG (`snap_XXX_estado.jpg`) **única y exclusivamente en cada transición de estado** para posibilitar una inspección visual manual retrospectiva de la validez de la toma de decisiones, sin sobrecargar el disco duro.

### D. Métricas Finales Producidas (Resultados)
El análisis posterior de estos logs generará las bases numéricas del paper:
1.  **Exactitud de Estados:** Precisión, Recall y F1-Score del sistema en reconocer la distracción comparado contra ground-truth humano (usando los snapshots).
2.  **Corrección de Transiciones:** Frecuencia de transiciones correctas, erróneas y espurias.
3.  **Análisis de Latencias:** Tiempo exacto transcurrido entre evento visual $\rightarrow$ cambio de estado $\rightarrow$ reacción mecánica/sonora.
4.  **Perfiles Físicos de Actuadores:** Mapeo de cómo los cambios de estado internos afectaron la interpolación suave de los servomotores.
5.  **Análisis Comparativo MediaPipe vs VLM:** Tasa de acuerdo (Agreement Rate) y análisis profundo cualitativo de los `ambiguous_cases`.

---

## 5. Output Esperado para el Paper (Figuras Planificadas)

De la ejecución de este sistema y la captura de sus logs, se espera extraer datos para modelar al menos las siguientes figuras dentro de la publicación final:
1.  **Arquitectura General del Sistema:** Diagrama de bloques (MediaPipe + VLM + State Machine + Motors).
2.  **Máquina de Estados:** Diagrama de flujo mostrando las transiciones de comportamiento (Apertura $\rightarrow$ Interacción $\leftrightarrow$ Espera $\rightarrow$ Cierre).
3.  **Esquema del Escenario Experimental:** Disposición física del participante y el robot.
4.  **Timeline de Eventos y Métricas:** Gráfico temporal de un trial del Escenario 2, mostrando cuándo el usuario miró otro lado, cuándo el sistema detectó la distracción y cuánto tardó en pausar el audio.
5.  **Gráficas de Actuadores:** Curvas de posición (e.g., Pitch de cuello, Párpados) a lo largo del tiempo, evidenciando las transiciones suaves gracias al interpolador lineal de 50Hz.
6.  **Gráfico de Desambiguación (MediaPipe vs VLM):** Matriz de confusión o diagramas de Venn demostrando cuántas veces MediaPipe falló geométricamente y fue salvado semánticamente por el VLM.

---

## 7. Pipeline de Análisis de Datos (Data Analysis)

Para procesar y evaluar formalmente los datos de los trials, se ha implementado un pipeline de análisis reproducible en Python (`analysis/analyze_iccas_logs.py`). Este script procesa los archivos CSV (frame a frame) y JSON (resumen) generados por `logger.py` y genera **estrictamente** los resultados listos para la publicación del paper, siguiendo la cadena causal: `human event -> perception -> social state -> expressive robot response`.

### 7.1 Figuras Generadas Automáticamente
1.  **`fig_representative_multimodal_timeline.png`**: Muestra la evolución temporal del trial (bandas de estado, mirada MediaPipe suavizada, puntos VLM discretos, audio y respuesta física del cuello).
2.  **`fig_latency_breakdown.png`**: Desglose de latencias de detección, acción y totales agrupadas por condición.
3.  **`fig_mediapipe_vlm_matrix.png`**: Matriz de evaluación cruzada (3x5) entre la percepción geométrica y semántica.
4.  **`fig_actuator_response_aligned.png`**: Curvas promediadas de actuadores en una ventana de [-2s, +4s] respecto a los eventos de pausa y reanudación.
5.  **`fig_ambiguous_case_examples.png`**: Mosaico de snapshots donde el sistema detectó una discrepancia relevante (o mensaje de "No ambiguous cases").

### 7.2 Tablas Exportadas
1.  `table_protocol_validation.csv`: Validación de la secuencia cronológica de estados (`transition_accuracy`).
2.  `table_latency_summary.csv`: Estadísticas descriptivas de latencias de reacción.
3.  `table_vlm_contribution.csv`: Métricas de aporte semántico (`phone_detection_count`, `agreement_rate`).
4.  `table_actuator_response.csv`: Perfiles físicos (`response_peak`, `settling_time_ms`).

### 7.3 Reportes Consolidados
*   **`ICCAS_ANALYSIS_REPORT.md`**: El documento principal para el paper con 9 secciones (Dataset overview, Protocol validation, Multimodal timeline, Latency analysis, VLM contribution, Ambiguous cases, Actuator behavior, Paper-ready summary, y Warnings/Limitations).
*   **`VLM_DIAGNOSTIC_REPORT.md`**: Evaluación de la salud del modelo VLM (estabilidad de parseo, distribución de confianza y detección de sesgos).

### 7.4 VLM Pretest Tool
Antes de recolectar datos oficiales, se debe validar el prompt mediante frames controlados:
```bash
python3 analysis/validate_vlm_prompt.py --frames_dir validation_frames
```
Genera una matriz de validación y un reporte de diagnóstico para asegurar que el modelo no esté sesgado hacia el target `"robot"`.

---

## 8. Trabajo Futuro

Para asegurar la rigurosidad y estabilidad del estudio actual, el protocolo documentado anteriormente representa la versión inamovible para la recolección de datos. Como consideraciones estrictamente futuras (post-publicación) se identifican:
*   **Sincronización Labial Dinámica:** Anclar el movimiento mandibular a la envolvente real de volumen del archivo de audio, en lugar de utilizar una función senoidal.
*   **VLM Activado por Eventos:** Migrar el *polling* estático del VLM a un sistema de triggers conectados directamente a cambios reportados por MediaPipe para reducir latencias.
*   **Grabación de Video Sincronizada:** Generar un log en formato `.mp4` con HUD de datos sobrepuesto, reemplazando el guardado de *snapshots* estáticos.
