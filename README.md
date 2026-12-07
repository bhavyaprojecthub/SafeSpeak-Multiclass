# Human Activity Recognition — Android

An Android app that classifies human motion — walking, standing, climbing up,
and climbing down — in real time, using only the phone's built-in motion
sensors. All inference runs entirely on-device.

## Demo

[Screen recording or GIF here]

## How it works

1. **Sensor input** — reads `TYPE_LINEAR_ACCELERATION` from the phone's
   accelerometer (gravity-compensated motion data) via Android's Sensor API
2. **Windowing** — buffers readings into fixed-size time windows to capture
   motion patterns over time, not just single instants
3. **Model inference** — a 1D CNN (trained in PyTorch, deployed with PyTorch
   Mobile) classifies each window into an activity
4. **Rule-based correction** — a lightweight post-processing layer smooths
   predictions and corrects edge cases using motion-magnitude heuristics
5. **UI** — Jetpack Compose displays the live predicted activity, confidence,
   and duration

## Tech stack

- **Language:** Kotlin
- **UI:** Jetpack Compose
- **ML runtime:** PyTorch Mobile (Lite Interpreter)
- **Model:** 1D CNN (Conv1d + BatchNorm + ReLU + MaxPool blocks), trained in
  PyTorch and exported via TorchScript
- **Sensors:** Android Sensor API (`SensorManager`, `TYPE_LINEAR_ACCELERATION`)

## Architecture

```
Phone sensors → sliding window buffer → CNN (PyTorch Mobile) →
rule-based correction → Jetpack Compose UI
```

## Setup / running it

1. Clone the repo
2. Open in Android Studio
3. Run on a physical device (sensors won't work properly in the emulator)

## Notes / limitations

- [Fill in once confirmed: dataset used for training, if known]
- No gyroscope data is currently used in inference, despite space reserved
  for it in the feature vector

## What I'd improve next

- Incorporate gyroscope data into the feature vector
- Replace hand-tuned motion thresholds with a learned smoothing approach
