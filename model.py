import torch
import torch.nn as nn
import torch.nn.functional as F


class PrunableLinear(nn.Module):
    def __init__(self, in_features,out_features):
        super().__init__()
        self.in_features=in_features
        self.out_features=out_features
        self.weight=nn.Parameter(torch.empty(out_features,in_features))
        self.bias=nn.Parameter(torch.zeros(out_features))
        self.gate_scores=nn.Parameter(torch.empty(out_features,in_features))
        nn.init.kaiming_uniform_(self.weight)
        nn.init.constant_(self.gate_scores,2.0)

    def forward(self,x):
        gates=torch.sigmoid(self.gate_scores)
        pruned_weights=self.weight*gates
        return F.linear(x,pruned_weights,self.bias)


class SelfPruningNet(nn.Module):
    def __init__(self,dropout=0.3):
        super().__init__()
        self.fc1=PrunableLinear(3072,512)
        self.fc2=PrunableLinear(512,256)
        self.fc3=PrunableLinear(256,10)
        self.drop=nn.Dropout(dropout)

    def forward(self,x):
        x=x.view(x.size(0),-1)
        x=self.drop(F.relu(self.fc1(x)))
        x=self.drop(F.relu(self.fc2(x)))
        return self.fc3(x)

    def sparsity_loss(self):
        losses =[]
        for m in self.modules():
            if isinstance(m,PrunableLinear):
                gates=torch.sigmoid(m.gate_scores)
                losses.append(gates.mean())
        return torch.stack(losses).mean()