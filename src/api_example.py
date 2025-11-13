import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Exemplo de loop de treinamento em Pytorch. Nossa API vai ser parecida
def pytorch_train(lambd):
    # dados mock
    x = torch.randn(100, 10)
    y = torch.randn(100, 1)

    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # modelo simples
    model = nn.Linear(10, 1)
    criterion = nn.MSELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01)

    num_epochs = 5

    for epoch in range(num_epochs):
        for inputs, targets in dataloader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            # adiciona regularizaçao L2 se lambd > 0
            if lambd > 0:
                l2_reg = sum(param.pow(2.0).sum() for param in model.parameters())
                loss += lambd * l2_reg

            loss.backward()
            optimizer.step()

        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {loss.item():.4f}")
