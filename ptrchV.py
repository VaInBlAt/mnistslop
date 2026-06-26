import torch
from func import load_dataset
from torch.nn import Sequential, CrossEntropyLoss, ReLU
from torch.optim import SGD

images, labels = load_dataset()
images_train, labels_train = torch.tensor(images[:50000]), torch.tensor(labels[:50000])
images_validation, labels_validation = torch.tensor(images[50000:]), torch.tensor(labels[50000:])

model = Sequential(
    torch.nn.Linear(784, 128),
    ReLU(),
    torch.nn.Linear(128, 10)
)

optimizer = SGD(model.parameters(), lr=0.1)

loss_fn = CrossEntropyLoss()
for _ in range(1000):
    if _ % 50 == 0:
        with torch.no_grad():
            print(_)
            print(loss_fn(model(images_validation), labels_validation))
            print((model(images_validation).argmax(1) == labels_validation).sum()/len(labels_validation)*100, '%')
        print(model[0].weight.mean().item())


    num = model(images_train)
    loss = loss_fn(num, labels_train)
    loss.backward()

    optimizer.step()
    optimizer.zero_grad()