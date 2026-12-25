import torch
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, required=True)
parser.add_argument("--prune", action="store_true")
parser.add_argument("--adaptive", action="store_true")
args = parser.parse_args()

prune, adaptive, seed = int(args.prune), int(args.adaptive), args.seed
path = f"checkpoints/{prune}{adaptive}weights{seed}.pth"

net = torch.load(path, map_location="cpu")

print(net["seed"], net["epochs"], net["val_r2"])
print(net["config"])
