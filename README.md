# IC-EEG

This repo constains the files I use and develop in my undergrad research project on brain semantic decoding using deeplearning on EEG signals. For more details, visit my Github page.

Repository layout:

- `eegnet.py`, `utils/` — shared model and data helpers (`utils/datagen.py` builds `train.npy`/`test.npy` from THINGS-EEG; `utils/eegdataset.py` wraps them as datasets).
- `data/` — single copies of generated `.npy` files that used to be duplicated across experiments (not versioned; see `data/README.md`).
- `experiments/eegnet/` — EEGNet on THINGS-EEG (Gifford preprocessing): `binaryEEGNet` (binary), `multiEEGNet` (multiclass / multisubject), `eegnetAlter` (xDAWN + EEGNet).
- `experiments/riemann/` — Riemannian classifiers: `riemannianMethods` (MDM/SVM, multisubject), `crossSVM` (leave-one-subject-out).
- `experiments/spdnet/` — SPD networks: `eegSPDNet`, `DoubleTS`, `euclideanSPDhybrid`, `neurReps`, `neuRepsTS`, `no_xDAWN`.
- `experiments/spectrogram/` — `spectrogramEEG_ResNet` (spectrograms + small ResNet).

Experiments and advances are most surely documented and commented on my Github page.

The datafiles generators and some imports consider my environment, so the codes will not run directly. If you want to reproduce the results, you will need to change the paths on them.

The libraries most used are:
- Numpy
- Matplotlib
- PyRiemann
- Braindecode
- Sklearn

it is possible that I forgot some.
