from train import train
from evaluate import evaluate

lambdas=[0.1,1.0,5.0]
results=[]

for lam in lambdas:
    print(f"\n{'='*50}")
    print(f"Training with lambda = {lam}")
    print(f"{'='*50}")
    model,test_loader,device=train(lam)
    acc,sparsity=evaluate(model,test_loader,device,lam)
    results.append((lam,acc,sparsity))

print(f"\n{'='*50}")
print(f"{'Lambda':<12} {'Test Accuracy':>15} {'Sparsity %':>12}")
print(f"{'-'*40}")
for lam,acc,sparsity in results:
    print(f"{lam:<12} {acc:>14.2f}% {sparsity:>11.2f}%")
print(f"{'='*50}")