import argparse
import os
import random

import numpy as np
import snntorch as snn
import torch
from neurobench.datasets import PrimateReaching
from sklearn.metrics import r2_score
from torch import nn
from torch.nn.utils import prune
from torch.utils.data import DataLoader, Subset

epochs = 1
lr = 1e-3


def set_seed(seed=0):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--prune", type=int, required=True)
args = parser.parse_args()


set_seed(args.seed)


dataset_train = PrimateReaching(
    file_path="./data/PrimateReaching",
    filename="indy_20160622_01",
    num_steps=1,
    train_ratio=0.75,
    biological_delay=0,
    spike_sorting=False,
    bin_width=0.004,
    remove_segments_inactive=False,
    download=True,
)

dataset_test_2 = PrimateReaching(
    file_path="./data/PrimateReaching",
    filename="indy_20160630_01",
    num_steps=1,
    train_ratio=0,
    biological_delay=0,
    spike_sorting=False,
    bin_width=0.004,
    remove_segments_inactive=False,
    download=True,
)

dataset_test_3 = PrimateReaching(
    file_path="./data/PrimateReaching",
    filename="indy_20170131_02",
    num_steps=1,
    train_ratio=0,
    biological_delay=0,
    spike_sorting=False,
    bin_width=0.004,
    remove_segments_inactive=False,
    download=True,
)

train_set = Subset(dataset_train, dataset_train.ind_train)
test_set_1 = Subset(dataset_train, dataset_train.ind_test)
test_set_2 = Subset(dataset_test_2, dataset_test_2.ind_test)
test_set_3 = Subset(dataset_test_3, dataset_test_3.ind_test)

train_loader = DataLoader(train_set, batch_size=256, shuffle=False)
test_loader_1 = DataLoader(test_set_1, batch_size=256, shuffle=False)
test_loader_2 = DataLoader(test_set_2, batch_size=256, shuffle=False)
test_loader_3 = DataLoader(test_set_3, batch_size=256, shuffle=False)


class SNN_2L(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.hidden = hidden_features
        self.fc1 = prune.l1_unstructured(
            nn.Linear(in_features, hidden_features, bias=False),
            name="weight",
            amount=args.prune / 100,
        )
        self.lif1 = snn.Leaky(
            beta=0.96,
            threshold=torch.ones(hidden_features),  # pyright: ignore
            reset_mechanism="zero",
        )
        self.fc2 = prune.l1_unstructured(
            nn.Linear(hidden_features, out_features, bias=False),
            name="weight",
            amount=args.prune / 100,
        )
        self.lif2 = snn.Leaky(beta=0.96, threshold=1e9, reset_mechanism="none")

        self.mem1, self.mem2 = None, None

    def reset(self):
        self.mem1 = self.lif1.init_leaky()
        self.mem2 = self.lif2.init_leaky()

    def single_forward(self, x):
        x = x.squeeze()

        cur1 = self.fc1(x)
        spk1, self.mem1 = self.lif1(cur1)
        cur2 = self.fc2(spk1)
        _, self.mem2 = self.lif2(cur2)

        return spk1, self.mem2.clone()

    def forward(self, x):
        predictions = []
        spikes = []

        for sample in range(x.shape[0]):
            spk, mem = self.single_forward(x[sample, ...])
            predictions.append(mem)
            spikes.append(spk)

        predictions = torch.stack(predictions)
        spikes = torch.stack(spikes)
        return predictions, spikes


def train_loop(dataloader, model, loss_fn, optimizer):
    model.train()
    size = len(dataloader.dataset)
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)
        model.reset()
        pred, _ = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            print(f"Trained: {batch * 256 / size * 100:.2f}%")


def test_loop(dataloader, model, loss_fn, target_rate, adapt, adapt_lr=0.1):
    model.eval()
    model.reset()
    original = model.lif1.threshold.clone()
    preds, targets = [], []

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred, spk = model(X)
            preds.append(pred.cpu())
            targets.append(y.cpu())

            if adapt:
                rate = spk.mean(dim=0)
                model.lif1.threshold += adapt_lr * (rate - target_rate)
                model.lif1.threshold.clamp_(0.5, 2.0)

    model.lif1.threshold.copy_(original)
    preds = torch.cat(preds, dim=0)
    targets = torch.cat(targets, dim=0)

    return r2_score(targets.numpy(), preds.numpy(), multioutput="uniform_average")


def measure_target_rate(model, dataloader):
    model.eval()
    model.reset()
    total, count = 0, 0
    with torch.no_grad():
        for X, _ in dataloader:
            _, spk = model(X.to(device))
            total = total + spk.sum(dim=0)
            count += spk.shape[0]
    return total / count


device = torch.device("cpu")
model = SNN_2L(96, 50, 2).to(device)
model.reset()
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
frozen_r2, adaptive_r2 = 0.0, 0.0

for step in range(epochs):
    train_loop(train_loader, model, loss_fn, optimizer)
    r2_val = test_loop(test_loader_1, model, loss_fn, None, False)

    print(f"R^2: {r2_val:.4f}")

target_rate = measure_target_rate(model, train_loader)

for name, loader in [
    ("day 0", test_loader_1),
    ("day 8", test_loader_2),
    ("day 223", test_loader_3),
]:
    frozen_r2 = test_loop(loader, model, loss_fn, target_rate, False)
    adaptive_r2 = test_loop(loader, model, loss_fn, target_rate, True)

    print(f"Frozen R^2 {name}: {frozen_r2:.4f}")
    print(f"Adaptive R^2 {name}: {adaptive_r2:.4f}")

torch.save(
    {
        "state_dict": model.state_dict(),
        "seed": args.seed,
        "epochs": epochs,
        "frozen_r2": frozen_r2,
        "adaptive_r2": adaptive_r2,
        "gain": adaptive_r2 - frozen_r2,
        "config": vars(args),
    },
    f"checkpoints/{args.prune}weights{args.seed}.pth",
)
