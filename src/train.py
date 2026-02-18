import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from .model import PRISMX
from .data_loader import WaferDataset
from .utils import set_seed

def train():
    set_seed()

    class_names = ["bridge","open","crack","cmp","ler","via","clean","other"]
    class_to_idx = {c:i for i,c in enumerate(class_names)}

    train_dataset = WaferDataset("dataset/train", class_to_idx, train=True)
    val_dataset = WaferDataset("dataset/val", class_to_idx, train=False)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PRISMX(num_classes=8).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(50):
        model.train()
        total_loss = 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss/len(train_loader)}")

    torch.save(model.state_dict(), "models/prismx_fp32.pth")

if __name__ == "__main__":
    train()
