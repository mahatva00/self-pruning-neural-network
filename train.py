import torch
import torch.nn as nn
from model import SelfPruningNet
from data import get_loaders


def train(lam,epochs=20,batch_size=128):
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader,test_loader=get_loaders(batch_size)
    model=SelfPruningNet().to(device)

    weight_params=[p for n,p in model.named_parameters() if 'gate' not in n]
    gate_params=[p for n,p in model.named_parameters() if 'gate' in n]

    optimizer=torch.optim.Adam([
        {'params':weight_params,'lr':1e-3,'weight_decay':1e-4},
        {'params':gate_params,'lr':1e-2,'weight_decay':0.0},
    ])
    criterion=nn.CrossEntropyLoss()

    for epoch in range(1,epochs + 1):
        effective_lam=min(lam,lam*epoch/10)  
        model.train()
        total_loss,correct,total=0,0,0

        for images,labels in train_loader:
            images,labels=images.to(device),labels.to(device)
            optimizer.zero_grad()
            outputs=model(images)
            ce_loss=criterion(outputs, labels)
            sp_loss=model.sparsity_loss()
            loss=ce_loss+effective_lam*sp_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate_params,max_norm=1.0)
            optimizer.step()
            total_loss+=loss.item()
            correct+=(outputs.argmax(1)==labels).sum().item()
            total+=labels.size(0)

        mean_gate=torch.sigmoid(model.fc1.gate_scores).mean().item()
        print(f"Epoch {epoch}/{epochs} | Loss: {total_loss/len(train_loader):.4f} "
              f"| Train Acc: {100*correct/total:.2f}% | Mean Gate: {mean_gate:.4f} "
              f"| eff_λ: {effective_lam:.3f}")

    return model,test_loader,device