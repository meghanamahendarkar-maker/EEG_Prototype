# Neurofield v2 • Accuracy and optimization report

The best binary test accuracy was 62.1% (CNN), and the best four-class test accuracy was 34.3% (DNN and CNN-LSTM). No model reached the validation accuracy target above 60% or the test accuracy target above 75%. Only the binary CNN-LSTM fell inside the requested 82–90% training interval.

## Selected checkpoints

| Classes | Model | Training | Validation | Test | Test balanced accuracy | Test macro F1 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | CNN | 76.0% | 53.1% | 62.1% | 62.5% | 0.613 |
| 2 | DNN | 70.6% | 53.9% | 57.1% | 57.9% | 0.533 |
| 2 | MiniRocket | 91.4% | 55.1% | 60.8% | 61.1% | 0.604 |
| 2 | CNN-LSTM | 86.0% | 55.1% | 61.4% | 62.0% | 0.601 |
| 4 | CNN | 39.6% | 29.0% | 32.9% | 33.3% | 0.303 |
| 4 | DNN | 67.8% | 28.5% | 34.3% | 34.5% | 0.336 |
| 4 | MiniRocket | 73.2% | 28.8% | 32.3% | 32.4% | 0.317 |
| 4 | CNN-LSTM | 42.6% | 28.7% | 34.3% | 34.3% | 0.345 |

## What the comparison measures

All six imagery runs of a participant stay in the same split. Training used S001–S008 and S013–S034 (30 participants). Validation used S009–S010 and S035–S040 (eight). The test used S041–S048 (eight), entirely fresh to this project before this experiment. S011–S012 had been tested during the pilot and were excluded. The binary task used 1,273 / 343 / 319 original accepted train / validation / test trials. The four-class task used 2,561 / 666 / 644. Models were scored on the identical rows within each task, with two different task-specific manifests. Per-class accuracy means recall on trials whose true label is that class.

The v1 and v2 experiments have different training and evaluation populations. Their headline scores do not measure the effect of optimization on a common cohort.

## How the models were optimized

- Two preprocessing profiles used 21 sensorimotor electrodes, 160 Hz, a 4–38 Hz passband, and a 350 µV peak-to-peak rejection rule on the imagery segment. Each epoch begins 0.5 s after the cue. The filter bank splits the signal at 4, 8, 12, 18, 26 and 38 Hz. Common-average and local spatial references produce power and correlation features across five windows. The second profile adds changes relative to a 1.5 s pre-cue baseline ending 0.25 s before the cue.
- Neural models compared three width/dropout/learning-rate/weight-decay configurations per profile. AdamW, dropout, gradient clipping, plateau-based learning-rate reduction and validation early stopping were applied. A random within-epoch time offset and feature jitter were used during fitting. Clean original training and validation trials were scored after each epoch with dropout disabled. Epoch loss is cross-entropy. DNN uses window summaries. The CNN uses temporal convolutions. CNN-LSTM also learns a recurrent sequence representation.
- MiniRocket transforms band-power envelopes and combines its features with average spectral features. Two kernel counts and four ridge penalties per profile yielded 16 candidate fits per task. Its training design includes one additional within-trial shifted view for each training trial. The scaler and transform fit only on training data. Ridge has no neural training epochs. Its candidate table records train and validation accuracy for every setting.
- In total, 68 candidate configurations were evaluated across both tasks. Validation balanced accuracy determined each winner. Neural ties used lower validation loss. Exact remaining ties retained the first candidate. The eight final checkpoints and development reports were hashed before evaluation of the new test subjects. Final scoring used original trials with the deterministic inference representation. No post-test tuning was performed.

## Why high training accuracy did not transfer

The binary CNN-LSTM achieved 86.0% training accuracy, 55.1% validation and 61.4% test. Binary MiniRocket reached 91.4% training and 55.1% validation, a 36.3 percentage-point gap. These gaps are consistent with fitting participant-specific patterns. The four-class CNN selected its first epoch and scored only 39.6% even on training data, suggesting limited class separation at the selected checkpoint. The four-class DNN reached 67.8% training but only 28.5% validation. Raising training accuracy alone would not address this gap.

Uniform guessing has expected accuracy of 50% for the binary task and 25% for the four-class task. Trial counts are unequal across participants after artifact rejection. Only eight independent people contributed final test data. The data do not establish a particular cause of each mistake or demonstrate clinical reliability. Run-dependent cue paradigms can also contribute to class differences. Time-domain filtering is offline and uses entire recordings; these results describe annotated retrospective classification.

## Evidence and verification

Open Accuracy, choose a v2 model and class count, and inspect the split metrics, target checks, model chart, per-class recalls, test confusion matrix, epoch curves, or ridge configurations. Evaluation additionally shows subject- and run-specific performance and report downloads. The full records are kept in each bundle's report.json, locked-selection.json and predictions.csv. docs/accuracy-results.csv contains the eight unrounded headline rows.

All eight v2 test reports, including their confusion matrices, were independently recalculated using the saved bundles and the source EDFs. The automated checks cover split independence, file locks, selection ranks, confusion-matrix totals, on-disk model loading and real worker classification. The historical release report is docs/COMPLETION-v1.md. Execution was verified on Linux. Native Windows setup is documented and remains untested.

The release passed 34 Python tests and four frontend tests. A Chromium workflow tested the compiled application from EDF upload through worker inference and report download. With networking disabled, all eight optimized bundles displayed their accuracy dashboards in the standalone HTML. No training or evaluation scores were estimated for missing metrics.
