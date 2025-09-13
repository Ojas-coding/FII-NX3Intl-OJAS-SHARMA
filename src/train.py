import torch
from torch import nn
from dataloader import dataloaders
from model import model as build_model
import os

def train_model():
    train_loader = dataloaders()
    model = build_model(pretrained=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(params=model.parameters(), lr=0.001)

    num_epochs = 10
    for epoch in range(num_epochs):
        model.train()
        run_loss = 0
        for images, label in train_loader:
            optimizer.zero_grad()
            output = model(images)
            loss = loss_fn(output, label)
            loss.backward()
            optimizer.step()
            run_loss += loss.item()
        print(f"Epoch {epoch+1}/{num_epochs}, Loss: {run_loss/len(train_loader):.3f}")
    os.makedirs("model", exist_ok=True)
    torch.save(model.state_dict(), "model/project.pth")
    print("Saved")
if __name__ == "__main__":
    train_model()