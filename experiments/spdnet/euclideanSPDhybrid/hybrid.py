# Lib
import sys
sys.path.append("/home/rffl/files/ic/utils/")
sys.path.append("/home/rffl/files/ic/")
import eegnet
import torch
from torch import nn
import datagen, eegdataset  # type: ignore
from spd_learn.modules import Shrinkage, SPDBatchNormMeanVar
from spd_learn.models import EEGSPDNet
from torch.utils.data import DataLoader
from torchmetrics.classification import ConfusionMatrix
import matplotlib.pyplot as plt
import numpy as np
import pyriemann as rmn
import time


# ----------------------------------------------------------------------------
# SPD branch
# ----------------------------------------------------------------------------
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
    def __init__(self, *args, initShrinkage=0.0, spdbn_momentum=0.1, karcher=1, **kwargs):
        super().__init__(*args, initShrinkage=initShrinkage, **kwargs)
        k, n_bimap = self.bimap_sizes
        initial_size = self.n_chans * self.n_filters
        final_size = int((self.n_chans * self.n_filters) / k ** n_bimap)
        self.spdbn_prespd = SPDBatchNormMeanVar(
            num_features=initial_size,
            momentum=spdbn_momentum,
            bias_requires_grad=False,  # G-phi fixed to I
            weight_requires_grad=True,
            n_iter=karcher,
        )
        self.spdbn_postspd = SPDBatchNormMeanVar(
            num_features=final_size,
            momentum=spdbn_momentum,
            bias_requires_grad=False,  # G-phi fixed to I
            weight_requires_grad=True,
            n_iter=karcher,
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.cov_pool(x)
        x = self.shrinkage(x)
        x = self.spdbn_prespd(x)
        x = self.spdnet[:-1](x)   # everything up to (but not including) LogEig
        x = self.spdbn_postspd(x)
        x = self.spdnet[-1](x)    # LogEig
        x = self.dropout(x)
        x = self.linear(x)
        return x


# ----------------------------------------------------------------------------
# Hybrid: EEGNet embedding + TSEEGNet embedding -> project -> sum -> FC head
# ----------------------------------------------------------------------------
class HybridNet(nn.Module):
    def __init__(self, n_chans, n_times, sfreq, n_classes,
                 embed_dim=128, eeg_drop=0.5, head_drop=0.5, spd_kwargs=None):
        super().__init__()
        spd_kwargs = spd_kwargs or {}

        # Branch 1: EEGNet as feature extractor
        self.eeg = eegnet.EEGNet(n_chans, n_times, sfreq, n_classes, P=eeg_drop)
        self.eeg.dense = nn.Identity()      # forward() returns flattened features

        # Branch 2: TSEEGNet (SPD) as feature extractor
        self.spd = TSEEGNet(n_chans, n_classes, **spd_kwargs)
        self.spd.linear = nn.Identity()     # forward() returns LogEig features

        # Infer each branch's embedding size with a dummy pass
        self.eval()
        with torch.no_grad():
            dummy = torch.randn(4, n_chans, n_times)
            d_eeg = self.eeg(dummy.unsqueeze(1)).shape[1]
            d_spd = self.spd(dummy).shape[1]
        self.train()

        # Project both to the same space (LayerNorm balances their scales)
        self.proj_eeg = nn.Sequential(nn.Linear(d_eeg, embed_dim), nn.LayerNorm(embed_dim))
        self.proj_spd = nn.Sequential(nn.Linear(d_spd, embed_dim), nn.LayerNorm(embed_dim))

        # FC classifier on the fused embedding
        self.head = nn.Sequential(
            nn.ELU(),
            nn.Dropout(head_drop),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.ELU(),
            nn.Dropout(head_drop),
            nn.Linear(embed_dim // 2, n_classes),
        )

    def forward(self, x):
        # accept (B, C, T) or (B, 1, C, T)
        if x.dim() == 4:
            x_eeg, x_spd = x, x.squeeze(1)
        else:
            x_eeg, x_spd = x.unsqueeze(1), x

        z = self.proj_eeg(self.eeg(x_eeg)) + self.proj_spd(self.spd(x_spd))
        return self.head(z)


def apply_maxnorm_hybrid(model, maxnorm_conv=1.0):
    """EEGNet's depthwise-conv max-norm (dense max-norm no longer applies)."""
    with torch.no_grad():
        w = model.eeg.conv2.weight
        norms = w.view(w.size(0), -1).norm(2, dim=1, keepdim=True)
        desired = torch.clamp(norms, max=maxnorm_conv)
        w.view(w.size(0), -1).mul_(desired / (1e-8 + norms))


# ----------------------------------------------------------------------------
# CutCat augmentation (cut & concatenate trials of the same class)
# ----------------------------------------------------------------------------
def cutcat(X, y, p=0.5, min_frac=0.2, max_frac=0.8):
    """
    For a fraction `p` of the trials in the batch, pick another trial of the
    SAME class, choose a random cut point, and build a new trial from
    [first part of the trial | second part of the partner].
    Labels are unchanged. Works for (B, C, T) and (B, 1, C, T) (time = last dim).
    """
    B, T = X.shape[0], X.shape[-1]
    dev = X.device

    # partner trial from the same class (a class with a single trial pairs with itself)
    partner = torch.arange(B, device=dev)
    for c in torch.unique(y):
        idx = (y == c).nonzero(as_tuple=True)[0]
        partner[idx] = idx[torch.randperm(len(idx), device=dev)]
    X_partner = X[partner]

    # random cut point per trial
    cut = torch.randint(int(min_frac * T), int(max_frac * T) + 1, (B,), device=dev)
    time_mask = torch.arange(T, device=dev)[None, :] < cut[:, None]    # (B, T): True = keep original
    # which trials get augmented
    apply = (torch.rand(B, device=dev) < p)[:, None]                   # (B, 1)
    keep_orig = time_mask | ~apply                                     # (B, T)

    # broadcast to X's shape: (B, 1, ..., T)
    keep_orig = keep_orig.view(B, *([1] * (X.dim() - 2)), T)
    return torch.where(keep_orig, X, X_partner)


# ----------------------------------------------------------------------------
# Training utilities
# ----------------------------------------------------------------------------
def regular_train(model, classVec, trainLoader, testLoader, epochs, device,
                  augment=True, aug_p=0.5):
    criterion = torch.nn.CrossEntropyLoss()

    # Separate LRs: SPD branch is often happier with a smaller one
    if isinstance(model, HybridNet):
        fusion_params = (list(model.proj_eeg.parameters())
                         + list(model.proj_spd.parameters())
                         + list(model.head.parameters()))
        optimizer = torch.optim.Adam([
            {"params": model.eeg.parameters(), "lr": 1e-3},
            {"params": model.spd.parameters(), "lr": 0.5e-3},
            {"params": fusion_params,          "lr": 1e-3},
        ])
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.5e-3)

    train_hist_loss, test_hist_loss = [], []
    train_hist_acc, test_hist_acc = [], []

    t = time.time()
    print(f"Begin {t}")
    for epoch in range(epochs):
        train_loss, train_acc = train(model, trainLoader, criterion, optimizer, device,
                                      augment=augment, aug_p=aug_p)
        test_loss, test_acc = test(model, testLoader, criterion, device)
        train_hist_loss.append(train_loss); train_hist_acc.append(train_acc)
        test_hist_loss.append(test_loss); test_hist_acc.append(test_acc)
        print(f"Epoch {epoch+1}: "
              f"Train loss {train_loss:.4f}, acc {train_acc:.4f} | "
              f"Test loss {test_loss:.4f}, acc {test_acc:.4f} | "
              f"Time {time.time() - t:.1f} s")
        t = time.time()

    confmat = ConfusionMatrix(task="multiclass", num_classes=len(classVec))

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    axs[0].plot(range(epochs), train_hist_loss, label="Train Loss")
    axs[0].plot(range(epochs), test_hist_loss, label="Test Loss")
    axs[0].legend()

    axs[1].plot(range(epochs), train_hist_acc, label="Train Accuracy")
    axs[1].plot(range(epochs), test_hist_acc, label="Test Accuracy")
    axs[1].legend()
    fig.savefig("train_test_loss_acc.png")

    model.eval()
    with torch.no_grad():
        for X, y in testLoader:
            X = X.to(device)
            y = y.to(device)

            logits = model(X)
            preds = torch.argmax(logits, dim=1)

            confmat.update(preds.cpu(), y.cpu())

    confmatrix = confmat.compute()
    plot_confusion_matrix(confmatrix, classVec)


def train(model, trainLoader, criterion, optimizer, device, augment=False, aug_p=0.5):
    torch.cuda.empty_cache()
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for X, y in trainLoader:
        X = X.to(device); y = y.to(device)
        if augment:
            X = cutcat(X, y, p=aug_p)   # train only, never on the test loader

        optimizer.zero_grad()
        y_hat = model(X)
        loss = criterion(y_hat, y)
        loss.backward()
        optimizer.step()
        if isinstance(model, HybridNet):
            apply_maxnorm_hybrid(model)

        total_loss += loss.item()
        pred = y_hat.argmax(dim=1)
        correct += pred.eq(y).sum().item()
        total += y.size(0)

    avg_loss = total_loss / len(trainLoader)
    acc = correct / total
    return avg_loss, acc


@torch.no_grad()
def test(model, testLoader, criterion, device):
    torch.cuda.empty_cache()
    model.eval()
    total_loss = 0
    correct = 0
    total = 0

    for X, y in testLoader:
        X = X.to(device); y = y.to(device)

        y_hat = model(X)
        total_loss += criterion(y_hat, y).item()

        pred = y_hat.argmax(dim=1)
        correct += pred.eq(y).sum().item()
        total += y.size(0)

    avg_loss = total_loss / len(testLoader)
    acc = correct / total
    return avg_loss, acc


def plot_confusion_matrix(confmatrix, class_names=None):
    plt.figure(figsize=(6, 5))
    plt.imshow(confmatrix, interpolation='nearest')
    plt.title("Confusion Matrix")
    plt.colorbar()

    num_classes = confmatrix.shape[0]

    if class_names is None:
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
    plt.savefig("confusion_matrix.png")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    device = "cuda:1" if torch.cuda.is_available() else "cpu"

    # Data config
    classVec = [i + 1 for i in range(10)]
    subVec = [i + 1 for i in range(10)]

    nClass = len(classVec)
    nSub = len(subVec)

    SFREQ = 100  # THINGS-EEG preprocessed: 100 time points per trial; verify this matches your Hz

    # Data gen
    train_path, test_path = datagen.generatedataset(classVec, subVec, 0.75, False)

    # xDAWN treatment
    xDAWNfilters = 5
    estimator = "lwf"

    X_train = np.load(train_path, allow_pickle=True)
    X_test = np.load(test_path, allow_pickle=True)

    y_train = np.array([])
    part = len(X_train) // len(classVec)
    for i in range(len(classVec)):
        y_train = np.concatenate([y_train, i * np.ones(part)])

    xdawn = rmn.estimation.Xdawn(nfilter=xDAWNfilters, estimator=estimator)
    xdawn.fit(X_train, y_train)

    X_train = np.einsum('fc,nct->nft', xdawn.filters_, X_train)
    X_test = np.einsum('fc,nct->nft', xdawn.filters_, X_test)

    np.save(train_path, X_train)
    np.save(test_path, X_test)

    n_chans = X_train.shape[1]   # xDAWN output channels (e.g. 50)
    n_times = X_train.shape[-1]

    # Dataset and Dataloader init
    trainDataset = eegdataset.KClassDataset(nClass, "./train.npy")
    trainLoader = DataLoader(trainDataset, 40, True, num_workers=4)

    testDataset = eegdataset.KClassDataset(nClass, "./test.npy")
    testLoader = DataLoader(testDataset, 40, True, num_workers=4)

    device = torch.device(device)
    model = HybridNet(
        n_chans=n_chans, n_times=n_times, sfreq=SFREQ, n_classes=nClass,
        embed_dim=128,
        spd_kwargs=dict(n_filters=10, bimap_sizes=(2, 1), filter_time_length=50,
                        final_layer_drop_prob=0.25, spd_drop_prob=0, karcher=3),
    ).to(device)

    regular_train(model, classVec, trainLoader, testLoader, 75, device,
                  augment=True, aug_p=0.5)


if __name__ == "__main__":
    main()