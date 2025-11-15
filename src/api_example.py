import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Exemplo de loop de treinamento em Pytorch. Nossa API vai ser parecida
def pytorch_train(lambd):
    # dados mock
    x = torch.randn(100, 10) # 100 amostras, 10 features
    y = torch.randn(100, 1) # 100 labels

    dataset = TensorDataset(x, y)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    # modelo simples
    model = nn.Linear(10, 1) # 10 features de entrada, 1 saída
    # No nosso caso, teria que ser o Sequential, com as camadas definidas pelo usuário.
    # Exemplo:
    # model = models.Sequential()
    # model.add(layers.Flatten(input_shape=(28, 28)))
    #
    # model.add(layers.Dense(128, kernel_initializer='glorot_uniform', activation='relu'))
    # model.add(layers.Dense(64, kernel_initializer='glorot_uniform', activation='relu'))
    #
    # model.add(layers.Dense(
    #     10, kernel_initializer='glorot_uniform', activation='softmax'))
    #
    # model.compile(optimizer='adam',
    #             loss='sparse_categorical_crossentropy',
    #             metrics=['accuracy'])

    criterion = nn.MSELoss() # Vamos fazer igual: Transformar em classes e passar a função para ser usada no loop de treinamento
    optimizer = optim.SGD(model.parameters(), lr=0.01) # Mesma coisa aqui.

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
