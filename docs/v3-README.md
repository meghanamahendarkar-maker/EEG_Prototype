# Neurofield v3 • spatial-filter experiment

This standalone research package contains 40 fitted checkpoints, predictions for each original test trial, model configurations, per-split accuracy and validation curves. Open Neurofield-Spatial-Results.html to explore results offline. Results by seed are in experiments/spatial-v3/results.csv; accuracy columns are fractions. The matched.csv comparison uses the intersection of accepted cue IDs, aligned at cue onset, on participants 57–64 for every model. Do not compare headline accuracies across different subject cohorts as a paired improvement.

## Data and evaluation
PhysioNet EEG Motor Movement/Imagery dataset v1.0.0, Gerwin Schalk (2009), https://doi.org/10.13026/C28G6P. Runs 04/08/12 provide left/right fist imagery, and 06/10/14 add both fists/both feet. The experiment used 384 EDF recordings from 64 participants. Subjects 1–48 trained the models, 49–56 selected checkpoints and ridge penalties, and 57–64 formed the new final test. Trial annotations determine the ground truth and cue timing. The classifier receives only EEG-derived values. Every run used seeds 101/202/303/404/505 and preserved the subject splits. The 40 checkpoints were locked before loading the final test trials. The release includes per-file acceptance counts and SHA-256 sums.

## Representation
Twenty-one sensorimotor channels, 160 Hz, three-second post-cue segments, 500 µV peak-to-peak rejection, and a 1.5 s pre-cue baseline ending 0.25 s before the cue. Filter-bank common spatial patterns are fitted on training labels only. The four bands cover 0.6–4, 4–8, 8–14 and 14–30 Hz. Each trial provides pre-cue-scaled power and signed amplitudes over short windows. CNN, DNN and CNN-LSTM use regularization, training-only temporal shifts and jitter, a learning-rate scheduler, and validation-based early stopping. MiniRocket + Ridge uses a fixed 1,680-kernel request with validation-based ridge penalty selection. The networks use validation balanced accuracy for checkpoint selection, with lower validation loss breaking ties. Training accuracy is measured on original unaugmented training epochs. Cue-locked responses can contribute to decoding; metrics describe retrospective imagery classification in this dataset.

## Run locally from the extracted folder
Use the Python 3.12 CPU environment from Neurofield v2, or create a Python 3.12 virtual environment and install requirements.txt. Real inference on the supplied sample:

    python -m research.predict_spatial samples/S011R04.edf --classes 2 --model CNN --seed 101

The supplied S011 sample is in the v3 training cohort and serves only as an execution example. For independent testing, use one of the designated test EDFs. For reproducibility on PowerShell:

    python -m research.download --subjects (1..64)

To retrain, first move the shipped experiments/spatial-v3 directory to a separate backup location. Then run:

    python -m research.spatial_trial fit
    python -m research.spatial_trial test

To recompute the matched comparison, point research.matched_spatial --old to the extracted earlier five-seed checkpoint folder (the directory containing CNN-2, CNN-4, etc.). The previous checkpoints are not required for v3 inference or training. All models were executed on Linux CPU. No GPU or hosted service is required. Native Windows execution was not verified.
