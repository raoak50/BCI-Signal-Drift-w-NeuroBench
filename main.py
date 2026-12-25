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


def set_seed(seed=0):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)

    torch.use_deterministic_algorithms(True, warn_only=True)


parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--prune", action="store_true")
parser.add_argument("--adaptive", action="store_true")
args = parser.parse_args()


set_seed(args.seed)


dataset = PrimateReaching(
    file_path="./data/PrimateReaching",
    filename="indy_20160622_01",
    num_steps=1,
    train_ratio=0.5,
    biological_delay=0,
    spike_sorting=False,
    bin_width=0.004,
    remove_segments_inactive=False,
    download=True,
)

train_set = Subset(dataset, dataset.ind_train)
test_set = Subset(dataset, dataset.ind_test)

train_loader = DataLoader(train_set, batch_size=256, shuffle=False)
test_loader = DataLoader(test_set, batch_size=256, shuffle=False)


class SNN_2L(nn.Module):
    def __init__(self, in_features, hidden_features, out_features):
        super().__init__()
        self.fc1 = prune.l1_unstructured(
            nn.Linear(in_features, hidden_features, bias=False),
            name="weight",
            amount=int(args.prune) * 0.8,
        )
        self.lif1 = snn.Leaky(
            beta=0.96,
            threshold=1.0,
            reset_mechanism="zero",
            learn_threshold=args.adaptive,
        )
        self.fc2 = prune.l1_unstructured(
            nn.Linear(hidden_features, out_features, bias=False),
            name="weight",
            amount=int(args.prune) * 0.8,
        )
        self.lif2 = snn.Leaky(
            beta=0.96,
            threshold=1e9,
            reset_mechanism="none",
            learn_threshold=args.adaptive,
        )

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

        return self.mem2.clone()

    def forward(self, x):
        predictions = []

        for sample in range(x.shape[0]):
            predictions.append(self.single_forward(x[sample, ...]))

        predictions = torch.stack(predictions)
        return predictions


def train_loop(dataloader, model, loss_fn, optimizer):
    model.train()
    size = len(dataloader.dataset)
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)
        model.reset()
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        if batch % 100 == 0:
            print(f"Trained: {batch * 256 / size * 100:.2f}%")


def test_loop(dataloader, model, loss_fn):
    model.eval()
    all_preds, all_targets = [], []

    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            all_preds.append(pred.cpu())
            all_targets.append(y.cpu())

    preds = torch.cat(all_preds, dim=0)
    targets = torch.cat(all_targets, dim=0)

    final_r2 = r2_score(targets.numpy(), preds.numpy(), multioutput="uniform_average")
    print(f"R2: {final_r2:.4f}")
    return final_r2


epochs = 10
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model = SNN_2L(96, 50, 2).to(device)
model.reset()
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
final_r2 = None

for step in range(epochs):
    train_loop(train_loader, model, loss_fn, optimizer)
    final_r2 = test_loop(test_loader, model, loss_fn)

torch.save(
    {
        "state_dict": model.state_dict(),
        "seed": args.seed,
        "epochs": epochs,
        "val_r2": final_r2,
        "config": vars(args),
    },
    f"checkpoints/{int(args.prune)}{int(args.adaptive)}weights{args.seed}.pth",
)
