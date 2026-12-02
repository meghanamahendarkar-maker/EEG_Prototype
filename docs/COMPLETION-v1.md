# Completion report

Neurofield ships a working local research application and a standalone browser demonstration. All eight bundles were trained on actual PhysioNet EEGMMIDB recordings. No generated EEG was used for training or testing.

## Measured results

Binary runs yielded 360 training, 90 validation and 90 test epochs. Four-class runs yielded 718 training, 180 validation and 180 test epochs. The subject split was 1–8 / 9–10 / 11–12. All four families within a task used exactly the same held-out trial IDs. A second evaluation pass loaded every saved bundle and reproduced its complete test metrics, including the confusion matrix.

| Task | Model | Accuracy | Balanced accuracy | Macro F1 | Macro precision | Macro recall | Train (s) | Test batch ms/trial | Peak sampled process MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-class | CNN | 58.89% | 59.14% | 58.47% | 59.61% | 59.14% | 1.81 | 0.071 | 301.5 |
| 2-class | DNN | 57.78% | 57.66% | 57.59% | 57.75% | 57.66% | 0.09 | 0.037 | 285.2 |
| 2-class | MiniRocket | 58.89% | 58.84% | 58.84% | 58.86% | 58.84% | 0.77 | 1.043 | 434.0 |
| 2-class | CNN-LSTM | 51.11% | 50.44% | 45.87% | 50.69% | 50.44% | 1.37 | 0.088 | 304.3 |
| 4-class | CNN | 30.56% | 31.03% | 25.80% | 38.83% | 31.03% | 4.45 | 0.116 | 301.5 |
| 4-class | DNN | 27.78% | 28.14% | 22.52% | 22.66% | 28.14% | 0.12 | 0.049 | 284.8 |
| 4-class | MiniRocket | 25.00% | 25.20% | 22.47% | 20.46% | 25.20% | 17.97 | 1.037 | 434.0 |
| 4-class | CNN-LSTM | 27.22% | 26.98% | 23.43% | 20.86% | 26.98% | 3.17 | 0.131 | 304.3 |

Training time includes fitting and validation selection. Test timing measures scoring the entire held-out batch and dividing by the trial count. It excludes EDF loading, queue waiting and preprocessing. Memory comes from a separate single-recording benchmark process. It measures process RSS sampled at 5 ms, including imports, model loading and inference. All speed and memory values depend on hardware and software.

## What works

- Offline browser playback with a real quantized waveform and saved model outputs. Twelve navigable screens cover the requested workflows and methodology.
- EDF upload and validation, original metadata, sample loading, channel and trial selection, raw/filtered overlays, zoom, epoch extraction, rejection settings and configuration history.
- Real neural and MiniRocket inference with versioned, checksummed bundles. Independent API and single worker, SQLite persistence, job timestamps, progress, failure recovery and retry.
- Trial scores, class labels, history, side-by-side predictions for repeat analyses, shared-cohort comparison, confusion matrices, loss curves, per-class and per-subject evaluation, CSV/JSON/text exports.
- Independently runnable training, evaluation, benchmark and reproducible demo-export scripts. Source-file hashes for the training subset are supplied.

## Verification

- 17 Python tests passed, including actual EDF upload, malformed files, run-dependent annotation decoding, filtering, artifact settings, all eight saved-model worker paths, checksum rejection, split integrity and failed-job retry.
- Three frontend component/helper tests passed. TypeScript and the Vite production build succeeded.
- Chromium workflow passed across all 12 screens, offline-data playback, channel visualization, cue jump, extraction, real file upload, queued inference, result display, evaluation downloads and mobile layout.
- Standalone HTML was opened as a local file with networking disabled. Waveform rendering and classification playback succeeded.
- The shipped backend and compiled frontend ran on Linux. Native Windows installation and the command launcher have not been executed on Windows.

## Interpretation and remaining work

Only 12 participants were used. With just two held-out participants per task, this pilot cannot establish reliable performance across users. Four-class balanced accuracy ranged from about 25% to 31%, close to the 25% uniform-guess baseline. Trial scores are uncalibrated. Four-class task families occur in different run contexts, which can introduce run-related confounding. No reference-paper reproduction or clinical validation was performed.

The dataset profile provides run IDs but no independent session IDs. Run-level evaluation is available. Cross-session claims would require suitable session metadata. Larger, prospectively held-out cohorts and an independently trained BCI Competition IV-2a adapter remain future work. No headset acquisition or continuous streaming was requested or implemented.

The single-file demo uses uPlot for interactive waveforms. The measured comparisons and learning curves use lightweight HTML and SVG to keep the browser workload low.
