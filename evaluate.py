import torch
import numpy as np
import matplotlib.pyplot as plt
from model import PrunableLinear


def get_accuracy(model, test_loader, device):
    model.eval()
    correct=0
    total=0
    with torch.no_grad():
        for images,labels in test_loader:
            images,labels=images.to(device),labels.to(device)
            outputs=model(images)
            correct+=(outputs.argmax(1)==labels).sum().item()
            total+=labels.size(0)
    return 100*correct/total


def get_sparsity(model,threshold=0.01):
    pruned=0
    total=0
    for m in model.modules():
        if isinstance(m,PrunableLinear):
            gates=torch.sigmoid(m.gate_scores).detach()
            pruned+=(gates<threshold).sum().item()
            total+=gates.numel()
    return 100*pruned/total


def get_all_gates(model):
    gates=[]
    for m in model.modules():
        if isinstance(m,PrunableLinear):
            gates.append(torch.sigmoid(m.gate_scores).detach().cpu().flatten())
    return torch.cat(gates).numpy()


def plot_gates(model,lam):
    gates=get_all_gates(model)
    plt.figure(figsize=(8,4))
    plt.hist(gates,bins=100,color='steelblue',edgecolor='none')
    plt.xlabel("Gate Value")
    plt.ylabel("Count")
    plt.title(f"Gate Distribution (lambda={lam})")
    plt.tight_layout()
    plt.savefig(f"gate_dist_lambda_{lam}.png", dpi=150)
    plt.close()
    print(f"Saved gate_dist_lambda_{lam}.png")


def evaluate(model,test_loader,device,lam):
    acc=get_accuracy(model,test_loader,device)
    sparsity=get_sparsity(model)
    plot_gates(model, lam)
    print(f"Lambda: {lam} | Test Accuracy: {acc:.2f}% | Sparsity: {sparsity:.2f}%")
    return acc,sparsity