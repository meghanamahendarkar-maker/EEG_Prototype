# Neurofield v4 • five-seed covariance ensembles
## Run one prediction
Install Python 3.12 x64 and the CPU dependencies, unzip the project and open the project folder in PowerShell.

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m research.predict_covariance samples/S073R04.edf --classes 2 --model CNN

S073R04.edf belongs to the untouched v4 final evaluation group. Model choices are CNN, DNN, CNN-LSTM, and MiniRocket. Use --classes 2 or 4. The output includes the annotation and predicted class for each accepted cue. This research package is separate from the existing Neurofield web application.

## Evaluation protocol
The PhysioNet EEG Motor Movement/Imagery Dataset v1.0.0 supplied six EDF recordings for each of 80 participants. Data source: Schalk G. (2009), DOI 10.13026/C28G6P, https://physionet.org/content/eegmmidb/1.0.0/. License: Open Data Commons Attribution v1.0, https://opendatacommons.org/licenses/by/1-0/. The included sample EDF is unmodified.

Participants 1–64 formed the training group; 65–72 were used for model selection; 73–80 were new test participants. Binary labels: left and right fist imagery (runs 04, 08, 12). Four-class adds both fists and both feet imagery (runs 06, 10, 14). Inputs contain only EEG-derived features. Recording names and annotation codes are used to identify ground truth, never as model input.

The training-only reference covariance is estimated per band from the training cohort. Nine locally referenced motor signals, four frequency bands, short-window log covariance, pre-cue covariance changes, and relative log power form the inputs. MiniRocket transforms local power sequences and uses ridge classification; the neural families use temporal summaries or convolutional/recurrent layers. Every family has five fits (seeds 101, 202, 303, 404, 505). Neural checkpoints are selected by validation balanced accuracy with lower validation loss as tie breaker. Ridge uses validation balanced accuracy to choose a penalty. Each family's ensemble averages decision scores normalized by a scale measured on the training set. Scale, network weights, and choices are locked before final testing. The validation and test accuracy in results.csv refer to trial-wise ensemble predictions. They are not the average of individual seed accuracies.

results.csv contains training, validation and test ensemble accuracies in percent, balanced test accuracy, macro F1, and test correct/total counts. Other evidence files are under experiments/covariance-v4/: predictions.csv lists every ensemble test decision, individual-fits.csv records all 40 fits, and per-seed and per-family JSON files give the confusion matrices and per-class breakdowns. Raw scores in the JSON are fractions. The training set accuracy is evaluated on original training epochs. The two tasks use different sets of runs; models within each task have identical test cue IDs.

## Reproduction
Run these commands in an independent copy of the extracted project after moving its supplied experiments/covariance-v4 folder to a backup location. Keep the source files, CPU requirements, and checksums.

    .\.venv\Scripts\python.exe -m research.download --subjects (1..80)
    .\.venv\Scripts\python.exe -m research.covariance_trial fit
    .\.venv\Scripts\python.exe -m research.covariance_trial test

Verification on Linux CPU included recalculating test correct/total counts, comparing all four families' trial IDs and predicting S073R04 directly from the EDF with all eight saved ensembles. Native Windows execution was not verified.
