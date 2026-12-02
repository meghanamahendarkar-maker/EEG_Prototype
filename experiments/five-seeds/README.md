# Five independent fits per model and task
The original Neurofield v2 project is the runtime. Extract this experiment pack alongside it. To reproduce, copy research/repeat_five.py into its research directory, install the project requirements, run python -m research.download --subjects with IDs 1 through 48, and run python -m research.repeat_five from the project root. Keep the original models/*-v2.0/report.json files for the selected settings. The script writes to experiments/five-seeds.

## Data
Schalk, G. (2009). PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0. https://physionet.org/content/eegmmidb/1.0.0/ (DOI 10.13026/C28G6P). Open Data Commons Attribution License v1.0. This experiment read 276 EDF files from 46 people. Inputs matched the project's saved SHA-256 recording manifest.

Train S001–S008, S013–S034 (30 participants). Validation S009–S010, S035–S040 (8). Held-out prediction S041–S048 (8). All groups are disjoint. The same splits were reused across all five seeds; this is not five-fold cross-validation. The held-out cohort is the same cohort already reported in v2.

Binary classes: 0 left fist, 1 right fist, runs 04/08/12. Four-class adds 2 both fists and 3 both feet from runs 06/10/14. Motor imagery only. Accepted binary train/validation/test: 1273/343/319. Four-class: 2561/666/644.

## Training and scoring
Seeds: 101, 202, 303, 404, 505. Independent fits from scratch. The v2 feature profile, architecture and hyperparameters were fixed per model. For neural models, validation balanced accuracy selects the checkpoint, with lower validation loss breaking ties. For Ridge, kernel count and penalty were fixed and MiniRocket kernels were fitted anew. Augmentation was training-only. All scores use original trials with deterministic inference, after reloading the fitted checkpoint. Same-data testing means predicting the very training rows used to fit the model. Training and same-data test accuracy therefore coincide. Held-out prediction accuracy uses separate participants. No best seed was selected.

## Files
EEG-Five-Run-Accuracies.csv gives all 40 fits as percentages and exact counts. summary.csv reports arithmetic means, sample standard deviations (percentage points), minima and maxima across seeds. predictions.csv contains the numeric prediction and observed class per original trial, seed, task, model and split. The model-task/seed folders contain weights or fitted MiniRocket + Ridge pipelines and metadata. The original v2 loader can load each folder. Per-seed variation describes sensitivity to initialization and training randomness on one fixed cohort, not uncertainty across new populations.
