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
    """'Single-BN' model: one SPDBatchNormMeanVar layer inserted before LogEig."""

    def __init__(self, *args, initShrinkage=0.0, spdbn_momentum=0.1, karcher=1, **kwargs):
        super().__init__(*args, initShrinkage=initShrinkage, **kwargs)
        k, n_bimap = self.bimap_sizes
        final_size = int((self.n_chans * self.n_filters) / k ** n_bimap)
        self.spdbn = SPDBatchNormMeanVar(
            num_features=final_size,
            momentum=spdbn_momentum,
            bias_requires_grad=False,  # G-phi fixed to I
            weight_requires_grad=True,
            n_iter=karcher
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.cov_pool(x)
        x = self.shrinkage(x)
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

    for X, y in trainLoader:
        X = X.to(device); y = y.to(device)

        optimizer.zero_grad()
        y_hat = model(X)
        loss = criterion(y_hat, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pred = y_hat.argmax(dim=1)
        correct += pred.eq(y).sum().item()
        total += y.size(0)

    return total_loss / len(trainLoader), correct / total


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


def evaluate_checkpoint(model, trainLoader, testLoader, classVec, run_dir, tag, device):
    """Computes + saves the confusion matrix (test) and LogEig-norm histograms (train+test) for a checkpoint."""
    print(f"      -> [{tag}] Setting model to eval...", flush=True)
    model.eval()
    
    # 1. Collect Train Norms
    print(f"      -> [{tag}] Processing Train batches for norms...", flush=True)
    collector = LogEigNormCollector(model)
    with torch.no_grad():
        for X, y in trainLoader:
            X = X.to(device)
            _ = model(X)  # Only need the forward pass to trigger the hook
    train_norms = collector.collect()
    collector.remove()

    # 2. Collect Test Norms and update Confusion Matrix
    print(f"      -> [{tag}] Processing Test batches for norms & confmat...", flush=True)
    confmat = ConfusionMatrix(task="multiclass", num_classes=len(classVec))
    collector = LogEigNormCollector(model)
    with torch.no_grad():
        for X, y in testLoader:
            X = X.to(device); y = y.to(device)
            logits = model(X)
            preds = torch.argmax(logits, dim=1)
            confmat.update(preds.cpu(), y.cpu())
    test_norms = collector.collect()
    collector.remove()

    # 3. Compute Confusion Matrix
    print(f"      -> [{tag}] Generating plots...", flush=True)
    cm = confmat.compute()
    plot_confusion_matrix(cm, classVec,
                           os.path.join(run_dir, f"confmat_{tag}.png"),
                           title=f"Confusion Matrix ({tag})")

    # 4. Plot overlaid Train vs Test Histogram
    fig = plt.figure(figsize=(6, 4))
    # Using density=True normalizes the histogram so they are comparable despite having different sample counts
    plt.hist(train_norms, bins=30, alpha=0.5, label='Train Norms', density=True)
    plt.hist(test_norms, bins=30, alpha=0.5, label='Test Norms', density=True)
    plt.title(f"LogEig output norm distribution ({tag})")
    plt.xlabel("||vec||"); plt.ylabel("Density")
    plt.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(os.path.join(run_dir, f"logeig_norms_{tag}.png"))
    plt.close(fig)
    
    # Save both arrays into a single compressed .npz file
    np.savez(os.path.join(run_dir, f"logeig_norms_{tag}.npz"), train=train_norms, test=test_norms)
    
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
    evaluate_checkpoint(model, trainLoader, testLoader, classVec, run_dir, "start", device)
    
    print(f"[run {run_idx + 1}] Start checkpoint finished. Starting epochs...", flush=True)

    train_hist_loss, test_hist_loss = [], []
    train_hist_acc, test_hist_acc = [], []
    frechet_norms = []

    best_test_loss = float("inf")
    best_epoch = -1

    t0 = time.time()
    for epoch in range(epochs):
        train_loss, train_acc = train(model, trainLoader, criterion, optimizer, device)
        test_loss, test_acc = test(model, testLoader, criterion, device)

        train_hist_loss.append(train_loss); train_hist_acc.append(train_acc)
        test_hist_loss.append(test_loss); test_hist_acc.append(test_acc)
        frechet_norms.append(get_frechet_mean(model))

        print(f"[run {run_idx + 1}] epoch {epoch + 1}/{epochs} "
              f"train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"test loss {test_loss:.4f} acc {test_acc:.4f} | "
              f"{time.time() - t0:.1f}s", flush=True)
        t0 = time.time()

        # ---- MIN LOSS checkpoint (best test loss so far) ----
        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_epoch = epoch
            save_weights(model, os.path.join(run_dir, "weights_minloss.pt"))
            evaluate_checkpoint(model, trainLoader, testLoader, classVec, run_dir, "minloss", device)

    # ---- FINAL checkpoint ----
    save_weights(model, os.path.join(run_dir, "weights_final.pt"))
    evaluate_checkpoint(model, trainLoader, testLoader, classVec, run_dir, "final", device)

    # per-run loss/accuracy curves
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    axs[0].plot(train_hist_loss, label="Train Loss")
    axs[0].plot(test_hist_loss, label="Test Loss")
    axs[0].axvline(best_epoch, color="k", linestyle="--", label="Min test loss epoch")
    axs[0].legend(); axs[0].set_title(f"Run {run_idx + 1} loss")

    axs[1].plot(train_hist_acc, label="Train Acc")
    axs[1].plot(test_hist_acc, label="Test Acc")
    axs[1].legend(); axs[1].set_title(f"Run {run_idx + 1} accuracy")
    fig.tight_layout()
    fig.savefig(os.path.join(run_dir, "loss_acc.png"))
    plt.close(fig)

    results_dict = {
        "train_loss": np.array(train_hist_loss),
        "test_loss": np.array(test_hist_loss),
        "train_acc": np.array(train_hist_acc),
        "test_acc": np.array(test_hist_acc),
        "frechet_norms": np.array(frechet_norms),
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
    
    # Stagger the workers slightly so they don't read the .npy files from disk simultaneously 
    time.sleep((run_indices[0] % 2) * 2) 
    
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

    N_RUNS = 10
    EPOCHS = 75
    XDAWN_FILTERS = 5
    OUT_DIR = "./spdbn_experiment_out"
    os.makedirs(OUT_DIR, exist_ok=True)

    # ---- data prep (xDAWN filtering, shared across all runs) ----
    print("Generating dataset and fitting xDAWN (CPU)...", flush=True)
    train_path, test_path = datagen.generatedataset(classVec, subVec, 0.75, False)
    estimator = "lwf"

    X_train = np.load(train_path, allow_pickle=True)
    X_test = np.load(test_path, allow_pickle=True)

    y_train = np.array([])
    part = len(X_train) // len(classVec)
    for i in range(len(classVec)):
        y_train = np.concatenate([y_train, i * np.ones(part)])

    xdawn = rmn.estimation.Xdawn(nfilter=XDAWN_FILTERS, estimator=estimator)
    xdawn.fit(X_train, y_train)

    X_train = np.einsum('fc,nct->nft', xdawn.filters_, X_train)
    X_test = np.einsum('fc,nct->nft', xdawn.filters_, X_test)

    np.save(train_path, X_train)
    np.save(test_path, X_test)

    # ---- Model Setup ----
    model_args = (50, 10)
    model_kwargs = dict(
        n_filters=10, bimap_sizes=(2, 1), filter_time_length=50,
        final_layer_drop_prob=0.25, spd_drop_prob=0, karcher=3,
        initShrinkage=0.1  # THIS IS THE CRITICAL FIX FOR THE TRAINING HANG
    )

    # ---- Split jobs for strict sequential execution ----
    # runs_gpu0 gets indices [0, 2, 4, 6, 8] (Runs 1, 3, 5, 7, 9)
    # runs_gpu1 gets indices [1, 3, 5, 7, 9] (Runs 2, 4, 6, 8, 10)
    runs_gpu0 = [i for i in range(N_RUNS) if i % 2 == 0]
    runs_gpu1 = [i for i in range(N_RUNS) if i % 2 != 0]
    
    print(f"Starting {N_RUNS} runs...", flush=True)
    print(f"-> cuda:0 will run sequentially: {[i+1 for i in runs_gpu0]}", flush=True)
    print(f"-> cuda:1 will run sequentially: {[i+1 for i in runs_gpu1]}", flush=True)
    
    ctx = mp.get_context('spawn')
    all_runs = []
    
    # Launch exactly 2 parallel workers running their respective lists
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as executor:
        f0 = executor.submit(
            run_sequential_on_gpu, "cuda:0", runs_gpu0, 
            nClass, classVec, model_args, model_kwargs, EPOCHS, OUT_DIR
        )
        f1 = executor.submit(
            run_sequential_on_gpu, "cuda:1", runs_gpu1, 
            nClass, classVec, model_args, model_kwargs, EPOCHS, OUT_DIR
        )

        all_runs.extend(f0.result())
        all_runs.extend(f1.result())

    # Sort results by run_idx to ensure the aggregation matches 1-10 logic
    all_runs.sort(key=lambda x: x['run_idx'])

    print("\nAggregating results...", flush=True)
    aggregate_and_plot(all_runs, EPOCHS, OUT_DIR)
    print(f"All done. Results saved under: {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()