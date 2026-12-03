# Lib
import sys
sys.path.append("/home/rffl/files/ic/utils/")

import os
import time
import numpy as np
import torch

# Force Matplotlib into headless mode to prevent display deadlocks in multiprocessing
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from torchmetrics.classification import ConfusionMatrix
import pyriemann as rmn
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import datagen, eegdataset  # type: ignore
from spd_learn.modules import Shrinkage, SPDBatchNormMeanVar
from spd_learn.models import EEGSPDNet


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
class EEGSPDNetLWF(EEGSPDNet):
    def __init__(self, *args, initShrinkage=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        n_cov = self.n_chans * self.n_filters
        self.shrinkage = Shrinkage(n_chans=n_cov, init_shrinkage=initShrinkage, learnable=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.cov_pool(x)
        x = self.shrinkage(x)
        x = self.spdnet(x)
        x = self.dropout(x)
        x = self.linear(x)
        return x


class TSEEGNet(EEGSPDNetLWF):
    """'Single-BN' model: one SPDBatchNormMeanVar layer inserted before LogEig,
    plus a second one right after shrinkage (pre-BiMap)."""

    def __init__(self, *args, initShrinkage=0.0, spdbn_momentum=0.1, karcher=1, **kwargs):
        super().__init__(*args, initShrinkage=initShrinkage, **kwargs)
        n_cov = self.n_chans * self.n_filters
        k, n_bimap = self.bimap_sizes
        final_size = int(n_cov / k ** n_bimap)

        # spdbn operates AFTER the BiMap layers (spdnet[:-1]), so its matrices
        # are final_size x final_size.
        self.spdbn = SPDBatchNormMeanVar(
            num_features=final_size,
            momentum=spdbn_momentum,
            bias_requires_grad=False,  # G-phi fixed to I
            weight_requires_grad=True,
            n_iter=karcher
        )

        # spdbn1 operates right after shrinkage, i.e. BEFORE the BiMap layers
        # have reduced dimensionality, so its matrices are n_cov x n_cov.
        # (This was previously built with num_features=final_size, which
        # caused a shape mismatch since it's applied to the pre-BiMap
        # covariance matrices, not the post-BiMap ones.)
        self.spdbn1 = SPDBatchNormMeanVar(
            num_features=n_cov,
            momentum=spdbn_momentum,
            bias_requires_grad=False,  # G-phi fixed to I
            weight_requires_grad=True,
            n_iter=karcher
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.cov_pool(x)
        x = self.shrinkage(x)
        x = self.spdbn1(x)
        x = self.spdnet[:-1](x)   # everything up to (but not including) LogEig
        x = self.spdbn(x)
        x = self.spdnet[-1](x)    # LogEig
        x = self.dropout(x)
        x = self.linear(x)
        return x


# ---------------------------------------------------------------------------
# Instrumentation helpers
# ---------------------------------------------------------------------------
def get_frechet_mean(model):
    """
    Frobenius norm of the running Fréchet mean tracked inside SPDBatchNormMeanVar.
    """
    mat = model.spdbn.running_mean
    return mat.detach().norm().item()


def get_grad_norm(model):
    """
    Total L2 norm of gradients across all parameters (global gradient norm).
    Call this AFTER loss.backward() and BEFORE optimizer.step()/zero_grad().
    """
    total_norm_sq = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm_sq += p.grad.detach().data.norm(2).item() ** 2
    return total_norm_sq ** 0.5


class LogEigNormCollector:
    """Forward hook that records the per-sample norm of the LogEig output."""

    def __init__(self, model):
        self.norms = []
        self.handle = model.spdnet[-1].register_forward_hook(self._hook)

    def _hook(self, module, inp, out):
        flat = out.detach().reshape(out.shape[0], -1)
        self.norms.append(flat.norm(dim=1).cpu().numpy())

    def collect(self):
        arr = np.concatenate(self.norms) if self.norms else np.array([])
        self.norms = []
        return arr

    def remove(self):
        self.handle.remove()


def save_weights(model, path):
    # Safely move just the state dict values to CPU for saving
    cpu_state = {k: v.cpu() for k, v in model.state_dict().items()}
    torch.save(cpu_state, path)


# ---------------------------------------------------------------------------
# Train / test epoch loops
# ---------------------------------------------------------------------------
def train(model, trainLoader, criterion, optimizer, device):
    torch.cuda.empty_cache()
    model.train()
    total_loss, correct, total = 0, 0, 0
    grad_norms = []  # per-batch gradient norm, for instability tracking

    for X, y in trainLoader:
        X = X.to(device); y = y.to(device)

        optimizer.zero_grad()
        y_hat = model(X)
        loss = criterion(y_hat, y)
        loss.backward()

        # Record global gradient norm BEFORE stepping (and before any clipping,
        # so spikes/instability are visible as-is)
        grad_norms.append(get_grad_norm(model))

        optimizer.step()

        total_loss += loss.item()
        pred = y_hat.argmax(dim=1)
        correct += pred.eq(y).sum().item()
        total += y.size(0)

    return total_loss / len(trainLoader), correct / total, grad_norms


@torch.no_grad()
def test(model, testLoader, criterion, device):
    torch.cuda.empty_cache()
    model.eval()
    total_loss, correct, total = 0, 0, 0

    for X, y in testLoader:
        X = X.to(device); y = y.to(device)
        y_hat = model(X)
        total_loss += criterion(y_hat, y).item()
        pred = y_hat.argmax(dim=1)
        correct += pred.eq(y).sum().item()
        total += y.size(0)

    return total_loss / len(testLoader), correct / total


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------
def plot_confusion_matrix(confmatrix, class_names, save_path, title="Confusion Matrix"):
    fig = plt.figure(figsize=(6, 5))
    plt.imshow(confmatrix, interpolation='nearest')
    plt.title(title)
    plt.colorbar()

    num_classes = confmatrix.shape[0]
    if not class_names:
        class_names = [str(i) for i in range(num_classes)]

    plt.xticks(range(num_classes), class_names, rotation=45)
    plt.yticks(range(num_classes), class_names)

    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, str(confmatrix[i, j].item()),
                     ha="center", va="center",
                     color="white" if confmatrix[i, j] > confmatrix.max() / 2 else "black")

    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def evaluate_checkpoint(model, testLoader, trainLoader, classVec, run_dir, tag, device):
    """Computes + saves the confusion matrix (test set) and the LogEig-norm
    distribution for BOTH the train and test sets, overlaid, for a checkpoint."""
    print(f"      -> [{tag}] Setting model to eval...", flush=True)
    model.eval()
    confmat_test = ConfusionMatrix(task="multiclass", num_classes=len(classVec))
    confmat_train = ConfusionMatrix(task="multiclass", num_classes=len(classVec))
    collector = LogEigNormCollector(model)

    print(f"      -> [{tag}] Starting test forward passes...", flush=True)
    with torch.no_grad():
        for X, y in testLoader:
            X = X.to(device); y = y.to(device)
            logits = model(X)
            preds = torch.argmax(logits, dim=1)
            confmat_test.update(preds.cpu(), y.cpu())

    test_norms = collector.collect()

    print(f"      -> [{tag}] Starting train forward passes (for confusion matrix + LogEig norm dist)...", flush=True)
    with torch.no_grad():
        for X, y in trainLoader:
            X = X.to(device); y = y.to(device)
            logits = model(X)  # forward pass triggers the LogEig hook too
            preds = torch.argmax(logits, dim=1)
            confmat_train.update(preds.cpu(), y.cpu())

    train_norms = collector.collect()
    collector.remove()

    print(f"      -> [{tag}] All batches done. Computing metrics...", flush=True)
    cm_test = confmat_test.compute()
    cm_train = confmat_train.compute()

    print(f"      -> [{tag}] Generating plots...", flush=True)
    plot_confusion_matrix(cm_test, classVec,
                           os.path.join(run_dir, f"confmat_test_{tag}.png"),
                           title=f"Confusion Matrix - test ({tag})")
    plot_confusion_matrix(cm_train, classVec,
                           os.path.join(run_dir, f"confmat_train_{tag}.png"),
                           title=f"Confusion Matrix - train ({tag})")

    # ---- LogEig output norm distribution: train vs test overlaid ----
    fig = plt.figure(figsize=(6, 4))
    bins = 30
    plt.hist(train_norms, bins=bins, alpha=0.5, density=True, label="train")
    plt.hist(test_norms, bins=bins, alpha=0.5, density=True, label="test")
    plt.title(f"LogEig output norm distribution ({tag})")
    plt.xlabel("Norms"); plt.ylabel("density")
    plt.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(run_dir, f"logeig_norms_{tag}.png"))
    plt.close(fig)

    np.save(os.path.join(run_dir, f"logeig_norms_train_{tag}.npy"), train_norms)
    np.save(os.path.join(run_dir, f"logeig_norms_test_{tag}.npy"), test_norms)

    print(f"      -> [{tag}] Checkpoint evaluation complete!", flush=True)
    model.train()


# ---------------------------------------------------------------------------
# Single run
# ---------------------------------------------------------------------------
def train_one_run(run_idx, model_args, model_kwargs, trainLoader, testLoader,
                  classVec, epochs, device, out_dir):
    run_dir = os.path.join(out_dir, f"run_{run_idx:02d}")
    os.makedirs(run_dir, exist_ok=True)

    model = TSEEGNet(*model_args, **model_kwargs).to(device)
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.5e-3)

    # ---- START checkpoint (random init) ----
    save_weights(model, os.path.join(run_dir, "weights_start.pt"))
    evaluate_checkpoint(model, testLoader, trainLoader, classVec, run_dir, "start", device)

    print(f"[run {run_idx + 1}] Start checkpoint finished. Starting epochs...", flush=True)

    train_hist_loss, test_hist_loss = [], []
    train_hist_acc, test_hist_acc = [], []
    frechet_norms = []
    grad_norm_mean_hist, grad_norm_max_hist = [], []
    grad_norm_all_batches = []  # flattened, in training order, for spike detection

    best_test_loss = float("inf")
    best_epoch = -1

    t0 = time.time()
    for epoch in range(epochs):
        train_loss, train_acc, batch_grad_norms = train(model, trainLoader, criterion, optimizer, device)
        test_loss, test_acc = test(model, testLoader, criterion, device)

        train_hist_loss.append(train_loss); train_hist_acc.append(train_acc)
        test_hist_loss.append(test_loss); test_hist_acc.append(test_acc)
        frechet_norms.append(get_frechet_mean(model))

        grad_norm_mean_hist.append(float(np.mean(batch_grad_norms)))
        grad_norm_max_hist.append(float(np.max(batch_grad_norms)))
        grad_norm_all_batches.extend(batch_grad_norms)

        print(f"[run {run_idx + 1}] epoch {epoch + 1}/{epochs} "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"test loss {test_loss:.4f} acc {test_acc:.4f} | "
              f"grad norm mean {grad_norm_mean_hist[-1]:.4f} max {grad_norm_max_hist[-1]:.4f} | "
              f"{time.time() - t0:.1f}s", flush=True)
        t0 = time.time()

        # ---- MIN LOSS checkpoint (best test loss so far) ----
        if test_loss < best_test_loss and epoch > 20:
            best_test_loss = test_loss
            best_epoch = epoch
            save_weights(model, os.path.join(run_dir, "weights_minloss.pt"))
            evaluate_checkpoint(model, testLoader, trainLoader, classVec, run_dir, f"minloss_{epoch}", device)

    # ---- FINAL checkpoint ----
    save_weights(model, os.path.join(run_dir, "weights_final.pt"))
    evaluate_checkpoint(model, testLoader, trainLoader, classVec, run_dir, "final", device)

    # ---- per-run loss / accuracy / Frobenius (Frechet) norm curves ----
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].plot(train_hist_loss, label="Train Loss")
    axs[0].plot(test_hist_loss, label="Test Loss")
    axs[0].axvline(best_epoch, color="k", linestyle="--", label="Min test loss epoch")
    axs[0].set_xlabel("epoch"); axs[0].legend(); axs[0].set_title(f"Run {run_idx + 1} loss")

    axs[1].plot(train_hist_acc, label="Train Acc")
    axs[1].plot(test_hist_acc, label="Test Acc")
    axs[1].set_xlabel("epoch"); axs[1].legend(); axs[1].set_title(f"Run {run_idx + 1} accuracy")

    axs[2].plot(frechet_norms, color="tab:purple")
    axs[2].set_xlabel("epoch"); axs[2].set_ylabel("||Frechet mean||")
    axs[2].set_title(f"Run {run_idx + 1} Frobenius norm of Frechet mean")

    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "loss_acc_frechet.png"))
    plt.close(fig)

    # ---- per-run gradient norm plots (numerical instability check) ----
    fig, axs = plt.subplots(1, 2, figsize=(12, 4))

    axs[0].plot(grad_norm_mean_hist, label="mean grad norm")
    axs[0].plot(grad_norm_max_hist, label="max grad norm", alpha=0.7)
    axs[0].set_xlabel("epoch"); axs[0].set_ylabel("grad norm")
    axs[0].set_yscale("log")
    axs[0].legend(); axs[0].set_title(f"Run {run_idx + 1} gradient norm per epoch")

    axs[1].plot(grad_norm_all_batches, linewidth=0.5)
    axs[1].set_xlabel("training iteration (all batches, all epochs)")
    axs[1].set_ylabel("grad norm")
    axs[1].set_yscale("log")
    axs[1].set_title(f"Run {run_idx + 1} per-batch gradient norm (spike detection)")

    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "grad_norms.png"))
    plt.close(fig)

    results_dict = {
        "train_loss": np.array(train_hist_loss),
        "test_loss": np.array(test_hist_loss),
        "train_acc": np.array(train_hist_acc),
        "test_acc": np.array(test_hist_acc),
        "frechet_norms": np.array(frechet_norms),
        "grad_norm_mean": np.array(grad_norm_mean_hist),
        "grad_norm_max": np.array(grad_norm_max_hist),
        "grad_norm_all_batches": np.array(grad_norm_all_batches),
        "best_epoch": best_epoch,
    }

    # Save all raw numerical metrics to a single compressed .npz file
    np.savez(os.path.join(run_dir, "metrics.npz"), **results_dict)

    return results_dict


# ---------------------------------------------------------------------------
# Cross-run aggregation
# ---------------------------------------------------------------------------
def aggregate_and_plot(all_runs, epochs, out_dir):
    n_runs = len(all_runs)

    # ---- Fréchet mean norm per epoch, all runs ----
    frechet_mat = np.stack([r["frechet_norms"] for r in all_runs])  # (n_runs, epochs)
    fig = plt.figure(figsize=(7, 5))
    for i in range(n_runs):
        plt.plot(frechet_mat[i], color="tab:blue", alpha=0.3)
    plt.plot(frechet_mat.mean(axis=0), color="tab:red", linewidth=2, label="mean across runs")
    plt.xlabel("epoch"); plt.ylabel("||Frechet mean||")
    plt.title("Frechet mean norm per epoch (all runs)")
    plt.legend()
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "frechet_mean_norm_per_epoch.png"))
    plt.close(fig)
    np.save(os.path.join(out_dir, "frechet_mean_norm.npy"), frechet_mat)

    # ---- Gradient norm per epoch, all runs (numerical instability, cross-run) ----
    grad_mean_mat = np.stack([r["grad_norm_mean"] for r in all_runs])  # (n_runs, epochs)
    grad_max_mat = np.stack([r["grad_norm_max"] for r in all_runs])    # (n_runs, epochs)

    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    for i in range(n_runs):
        axs[0].plot(grad_mean_mat[i], color="tab:blue", alpha=0.3)
        axs[1].plot(grad_max_mat[i], color="tab:orange", alpha=0.3)
    axs[0].plot(grad_mean_mat.mean(axis=0), color="tab:red", linewidth=2, label="mean across runs")
    axs[1].plot(grad_max_mat.mean(axis=0), color="tab:red", linewidth=2, label="mean across runs")
    axs[0].set_yscale("log"); axs[1].set_yscale("log")
    axs[0].set_xlabel("epoch"); axs[0].set_ylabel("mean grad norm")
    axs[1].set_xlabel("epoch"); axs[1].set_ylabel("max grad norm")
    axs[0].set_title("Mean gradient norm per epoch (all runs)")
    axs[1].set_title("Max gradient norm per epoch (all runs)")
    axs[0].legend(); axs[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "grad_norm_per_epoch.png"))
    plt.close(fig)
    np.save(os.path.join(out_dir, "grad_norm_mean.npy"), grad_mean_mat)
    np.save(os.path.join(out_dir, "grad_norm_max.npy"), grad_max_mat)

    # ---- Normalized loss mean/std per epoch (per-run min-max normalized to [0,1]) ----
    for split in ("train_loss", "test_loss"):
        mat = np.stack([r[split] for r in all_runs])  # (n_runs, epochs)
        mn = mat.min(axis=1, keepdims=True)
        mx = mat.max(axis=1, keepdims=True)
        norm_mat = (mat - mn) / (mx - mn + 1e-12)

        mean_curve = norm_mat.mean(axis=0)
        std_curve = norm_mat.std(axis=0)

        fig = plt.figure(figsize=(7, 5))
        plt.plot(mean_curve, label="mean")
        plt.fill_between(range(epochs), mean_curve - std_curve, mean_curve + std_curve,
                          alpha=0.3, label="+/- 1 std")
        plt.xlabel("epoch"); plt.ylabel("normalized loss [0,1]")
        plt.title(f"Normalized {split.replace('_', ' ')} - mean +/- std across {n_runs} runs")
        plt.legend()
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"normalized_{split}_mean_std.png"))
        plt.close(fig)
        np.save(os.path.join(out_dir, f"normalized_{split}.npy"), norm_mat)


# ---------------------------------------------------------------------------
# Parallel Worker Pipelines
# ---------------------------------------------------------------------------
def run_sequential_on_gpu(device_str, run_indices, nClass, classVec, model_args, model_kwargs, epochs, out_dir):
    """Pipeline to run a list of jobs sequentially on a single GPU."""
    # Prevent CPU thread thrashing between workers
    torch.set_num_threads(4)

    device = torch.device(device_str)
    results = []

    for run_idx in run_indices:
        # Re-initialize dataloaders for each run
        trainDataset = eegdataset.KClassDataset(nClass, "./train.npy")
        testDataset = eegdataset.KClassDataset(nClass, "./test.npy")

        # num_workers=0 prevents nested multiprocessing deadlocks
        trainLoader = DataLoader(trainDataset, 40, True, num_workers=0)
        testLoader = DataLoader(testDataset, 40, True, num_workers=0)

        print(f"\n===== RUN {run_idx + 1} starting on {device_str} =====", flush=True)
        print(f"[run {run_idx + 1}] Building model and running start checkpoint...", flush=True)

        res = train_one_run(
            run_idx, model_args, model_kwargs,
            trainLoader, testLoader,
            classVec, epochs, device, out_dir
        )

        res['run_idx'] = run_idx
        results.append(res)

    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    classVec = [i + 1 for i in range(10)]
    subVec = [i + 1 for i in range(10)]
    nClass = len(classVec)

    N_RUNS = 12
    EPOCHS = 50
    OUT_DIR = "./spdbn_experiment_out"
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Generating dataset (CPU)...", flush=True)
    train_path, test_path = datagen.generatedataset(classVec, subVec, 0.75, False)

    X_train = np.load(train_path, allow_pickle=True)
    X_test = np.load(test_path, allow_pickle=True)

    y_train = np.array([])
    part = len(X_train) // len(classVec)
    for i in range(len(classVec)):
        y_train = np.concatenate([y_train, i * np.ones(part)])

    np.save(train_path, X_train)
    np.save(test_path, X_test)

    # ---- Model Setup ----
    model_args = (17, 10)
    model_kwargs = dict(
        n_filters=10, bimap_sizes=(2, 1), filter_time_length=50,
        final_layer_drop_prob=0.25, spd_drop_prob=0, karcher=3,
        initShrinkage=0.1
    )

    # ---- Split jobs for strict sequential execution ----
    # runs_gpu0 gets indices [0, 4, 8]   (Runs 1, 5, 9)
    # runs_gpu1 gets indices [1, 5, 9]   (Runs 2, 6, 10)
    # runs_gpu2 gets indices [2, 6, 10]  (Runs 3, 7, 11)
    # runs_gpu3 gets indices [3, 7, 11]  (Runs 4, 8, 12)
    runs_gpu0 = [i for i in range(N_RUNS) if i % 4 == 0]
    runs_gpu1 = [i for i in range(N_RUNS) if i % 4 == 1]
    runs_gpu2 = [i for i in range(N_RUNS) if i % 4 == 2]
    runs_gpu3 = [i for i in range(N_RUNS) if i % 4 == 3]

    print(f"Starting {N_RUNS} runs...", flush=True)
    print(f"-> cuda:0 will run sequentially: {[i+1 for i in runs_gpu0]}", flush=True)
    print(f"-> cuda:1 will run sequentially: {[i+1 for i in runs_gpu1]}", flush=True)
    print(f"-> cuda:2 will run sequentially: {[i+1 for i in runs_gpu2]}", flush=True)
    print(f"-> cuda:3 will run sequentially: {[i+1 for i in runs_gpu3]}", flush=True)

    ctx = mp.get_context('spawn')
    all_runs = []

    # Launch exactly 4 parallel workers running their respective lists
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as executor:
        f0 = executor.submit(
            run_sequential_on_gpu, "cuda:0", runs_gpu0,
            nClass, classVec, model_args, model_kwargs, EPOCHS, OUT_DIR
        )
        f1 = executor.submit(
            run_sequential_on_gpu, "cuda:1", runs_gpu1,
            nClass, classVec, model_args, model_kwargs, EPOCHS, OUT_DIR
        )
        f2 = executor.submit(
            run_sequential_on_gpu, "cuda:2", runs_gpu2,
            nClass, classVec, model_args, model_kwargs, EPOCHS, OUT_DIR
        )
        f3 = executor.submit(
            run_sequential_on_gpu, "cuda:3", runs_gpu3,
            nClass, classVec, model_args, model_kwargs, EPOCHS, OUT_DIR
        )

        all_runs.extend(f0.result())
        all_runs.extend(f1.result())
        all_runs.extend(f2.result())
        all_runs.extend(f3.result())

    # Sort results by run_idx to ensure the aggregation matches 1-12 logic
    all_runs.sort(key=lambda x: x['run_idx'])

    print("\nAggregating results...", flush=True)
    aggregate_and_plot(all_runs, EPOCHS, OUT_DIR)
    print(f"All done. Results saved under: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()