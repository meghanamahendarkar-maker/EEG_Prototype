# Neurofield • EEG motor imagery research platform

**First look:** double-click **Neurofield-Demo.html** in the extracted folder. It runs in your browser without Python, internet, installation or a headset. Choose **Upload → Load sample recording** to inspect the signal. Choose **Results → Replay predictions** to see the saved classifier outputs. Demo history stays in the browser.

**Real inference:** the application includes eight optimized v2 bundles and eight historical v1 bundles, a prebuilt React interface and one real, annotated sample EDF. No training or dataset download is required for inference.

## Windows installation in VS Code

1. Extract the entire ZIP. Open the **neurofield** folder in VS Code using **File → Open Folder**. Open **Terminal → New Terminal** (PowerShell). You should see README.md when you run `dir`.
2. Install 64-bit **Python 3.12** with the Windows Python launcher. The shipped build requires no Node.js to run. For frontend development use Node.js 22 LTS or 24 with npm.
3. Run these commands in the project directory. They use the virtual environment directly and work without activating PowerShell scripts.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Start-Neurofield.cmd
```

4. Open **http://127.0.0.1:8000**, select **Real inference**, then **Upload → Load sample recording**. The sample is S011R04.edf, from a participant excluded from training and validation.
5. Inspect **Signal explorer**. In **Preprocessing**, try selecting C3, CZ and C4, then select **Extract trials**. The extraction history shows the time and configuration revision.
6. Open **Results**, choose a bundle, and select **Queue inference**. The worker processes the job in the background. Once it succeeds, inspect the trial predictions. The v2 montage accepts 14 of 15 cues in this sample; v1 accepts all 15. Try a second bundle on the same recording to compare predictions by epoch. Scores are raw logits or decision margins, with class order in **Models**.
7. Open **Accuracy** for split metrics, target attainment, learning curves and validation sweeps. Choose **Comparison** to compare held-out results, or **Evaluation** for the confusion matrix, loss or penalty curve, per-class metrics, subject and run breakdowns, CSV, JSON and text reports. These results are from the precomputed evaluation cohort. Uploading a new recording generates its own job results.

Close the two service windows to stop real mode. Jobs, uploads, and preprocessing history persist under `var/`. For a separate workspace set the `EEG_STATE` environment variable in both service terminals. Keep the server on the local loopback interface. This build has no multi-user authentication.

### Manual startup and frontend development

Open two terminals at the project root. Run one command per terminal:

```powershell
.\.venv\Scripts\python.exe -m uvicorn apps.api.main:app --host 127.0.0.1 --port 8000
```

```powershell
.\.venv\Scripts\python.exe -m apps.worker.main
```

For React development, open a third terminal:

```powershell
cd apps/web
npm ci
npm run dev
```

Use the localhost URL printed by Vite. The development server proxies /api to port 8000. To update the shipped web build, run `npm run build` from apps/web. To rebuild the offline HTML after changing the frontend, also run `npx vite build --mode offline`, return to the project root, and run `.\.venv\Scripts\python.exe -m research.offline`.

## Reproduce the optimized v2 experiments

The **Accuracy** screen opens directly at **http://127.0.0.1:8000/#accuracy**. In standalone mode, open Neurofield-Demo.html and select Accuracy. Each v2 bundle has measured split metrics. The v1 pilot did not record training accuracy.

From the project root in PowerShell, these commands download the original EDFs and independently reproduce model selection and final evaluation. Downloading subjects 1–48 uses about 705 MiB. Participants 11 and 12 remain outside the v2 experiment. A fresh set of working directories is required. The commands write the new bundles into a separate directory so that the shipped evidence is preserved.

```powershell
.\.venv\Scripts\python.exe -m research.download --subjects (1..48)
.\.venv\Scripts\python.exe -m research.optimize select --work experiments/optimization
.\.venv\Scripts\python.exe -m research.optimize select --config research/optimization-baseline.json --work experiments/baseline
.\.venv\Scripts\python.exe -m research.choose_profile
.\.venv\Scripts\python.exe -m research.optimize finalize --work experiments/locked --out experiments/reproduced-models
.\.venv\Scripts\python.exe -m research.evaluate models/CNN-4-v2.0
```

The final command recomputes the shipped CNN test report from EDFs and weights. Substitute any v2 folder name to evaluate another bundle. The two selection commands fit only on training participants and perform model selection on validation participants. The merge command uses their measured validation balanced accuracy. Finalization verifies all eight report and checkpoint hashes before extracting held-out trials. The per-recording acceptance counts in research/audits and raw-file checksums in research/recording-sha256.json identify the cohort. Per-model CSV files list individual held-out trial IDs and predictions. Each model's locked-selection.json contains the pre-test metrics and every candidate's epoch or ridge history.

## Research workflow

All commands below run from the project root. The historical v1 cohort uses 72 recordings, six imagery runs per subject. The dataset download is about 177 MiB. The ZIP includes a demo recording and a separate regression-test recording. Download the other recordings to rerun training or to independently recalculate the full evaluation.

```powershell
.\.venv\Scripts\python.exe -m research.download
.\.venv\Scripts\python.exe -m research.evaluate models/CNN-4-v1.0
.\.venv\Scripts\python.exe -m research.train --stage 2 --out experiments/binary
.\.venv\Scripts\python.exe -m research.train --stage 4 --out experiments/four
```

To train one family, append `--models CNN`, `--models DNN`, `--models MiniRocket`, or `--models CNN-LSTM`. For a new registered release, copy research/config.json, change its version to a new value (for example 1.1), and run:

```powershell
Copy-Item research/config.json research/config-v1.1.json
# Edit the version in research/config-v1.1.json to 1.1 before continuing.
.\.venv\Scripts\python.exe -m research.train --stage 4 --config research/config-v1.1.json --out models
```

Real mode discovers completed model folders under models/. A completed bundle contains report.json, predictions.csv, and weights.pt or pipeline.joblib. Inference checks its model file against the SHA-256 digest in the report. Load only bundles you generated or independently trust. Use a fresh output directory for each training run.

```powershell
.\.venv\Scripts\python.exe -m research.benchmark
.\.venv\Scripts\python.exe -m research.demo
```

Benchmarking runs each model in a fresh process. The metrics include the median warm batch time over five passes and the maximum observed process RSS sampled at 5 ms intervals. Memory includes the Python runtime and libraries. Demo generation rebuilds recorded data for the React app. Rebuild the frontend and offline HTML afterward to publish updated demo results.

**Hardware.** A GPU is optional. The included experiments and tests used CPU. Neural training and inference use two PyTorch threads, MiniRocket uses one job, and the worker allows one job at a time. The included inference workload used about 285–442 MiB of sampled process memory. This excludes the API, browser, operating system and installation overhead. A 64-bit laptop with 8 GB RAM and several GB of free disk is a practical starting estimate for reproducing this pilot. Larger cohorts increase memory because training assembles epochs in RAM. MiniRocket's first run can take longer while Numba compiles its kernels.

## Architecture and evidence

| Location | Contents |
|---|---|
| apps/web | TypeScript, React, Vite, Tailwind, Lucide, lazy-loaded uPlot interactive signal charts and a compiled build |
| apps/api | FastAPI endpoints, EDF validation, preview, preprocessing, model reports, queue submission and static frontend |
| apps/worker | Independent one-job worker with lock, heartbeat, retryable failure history |
| packages/eeg.py | PhysioNet decoding, motor montage, resampling, filtering, reject threshold and epoch extraction |
| packages/models.py | Three neural architectures, Welch features, MiniRocket/Ridge inference and model integrity checks |
| packages/store.py | SQLite persistence through SQLAlchemy |
| research | Download, experiment configuration, raw-file hashes, training, independent evaluation, benchmarking and demo export |
| models | Sixteen fitted bundles, trial predictions, reports, benchmarks |
| samples | One original PhysioNet EDF+ recording |
| docs | Completion report, dataset sources, attribution and licensing |
| tests, apps/web/tests | Backend, integration and browser workflow tests |

The API reference at **http://127.0.0.1:8000/docs** includes recording, preview, preprocessing/history, model registry, comparison, evaluation export, job submission/status/retry and health endpoints. Completed job responses include result rows and timestamps. The new job returned by a retry retains the original failed job in history.

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests
cd apps/web
npm ci
npm test
npm run build
```

To repeat the browser workflow, start the API and worker with a separate EEG_STATE directory. The test uploads a sample and creates a real job. From apps/web run:

```powershell
$env:CHROME_PATH = "C:\Program Files\Google\Chrome\Application\chrome.exe"
$env:EEG_URL = "http://127.0.0.1:8000"
node tests/workflow.mjs
```

Point CHROME_PATH to an installed Chromium-based browser such as Chrome or Edge. The shipped tests were exercised on Linux. Windows setup commands and the launcher are supplied for local execution.

## Troubleshooting

| Symptom | Action |
|---|---|
| py is missing | Install Python 3.12 x64 and its launcher. Restart the VS Code terminal. |
| A dependency has no compatible wheel | Check `py -3.12 -V` and 64-bit architecture. Use the pinned CPU environment for the serialized MiniRocket pipeline. |
| Job remains queued | Open Settings and check the worker heartbeat. Start the worker in the same directory/environment as the API. |
| Worker reports a lock timeout | An existing worker already owns the workspace. Use that worker or close it before restarting. |
| Unknown run or no usable trials | Use genuine EDF+ annotations, preserve SxxxRyy.edf naming, check montage, duration, rejection and dataset profile. Unknown T1/T2 context is never guessed. |
| Training folder already exists | Choose a new output directory or version. Previous bundles are retained. |
| Wrong class count | Select a four-class bundle for runs 06, 10 and 14. Binary bundles support the left/right runs only. |
| Demo opens but real inference is unavailable | Launch the API and worker, then open the local HTTP address. The standalone HTML is for browser playback. |
| Local port is occupied | Close the previous process or launch Uvicorn on another port and open that address. Update the Vite proxy if developing on a different API port. |

See docs/COMPLETION.md for v2 measurements and limitations and docs/DATA.md for source attribution.
