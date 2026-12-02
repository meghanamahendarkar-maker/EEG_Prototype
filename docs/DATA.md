# Dataset and attribution

The included file samples/S011R04.edf is an unmodified recording from the EEG Motor Movement/Imagery Dataset, version 1.0.0. The browser waveform example is a quantized, processed derivative. The model bundles were trained on other participants. S011 belongs to the v1 test cohort and is excluded from v2 training, validation and testing. The unmodified EDF in tests/fixtures/S041R04.edf is from the fresh v2 test cohort and supports inference regression testing. Both EDF files have the attribution and license below.

Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet. RRID:SCR_007345. https://doi.org/10.13026/C28G6P

Dataset and terms: https://physionet.org/content/eegmmidb/1.0.0/  
Open Data Commons Attribution License v1.0: https://opendatacommons.org/licenses/by/1-0/

Original instrumentation: Schalk G, McFarland DJ, Hinterberger T, Birbaumer N, Wolpaw JR. BCI2000: A general-purpose brain-computer interface system. IEEE Transactions on Biomedical Engineering 51(6), 1034–1043 (2004).

PhysioNet: Pollard TJ et al. PhysioNet as a global platform for biomedical research. Nature Health (2026). https://doi.org/10.1038/s44360-026-00096-z

## Profiles
The PhysioNet reader in packages/eeg.py exposes recording metadata, event decoding and epoch extraction. EDF waveform inspection also works without known cue context. Real classification requires recognized run names, annotations and the electrodes required by the selected bundle (nine for v1 or 21 for v2).

BCI Competition IV-2a is a future adapter. Its GDF input and left hand / right hand / both feet / tongue label space require a separate decoder, montage, preprocessing recipe and fitted models. PhysioNet bundles cannot be reused for this label space.
