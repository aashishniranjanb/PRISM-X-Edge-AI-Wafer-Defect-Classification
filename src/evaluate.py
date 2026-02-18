import torch
from torch.utils.data import DataLoader
from .model import PRISMX
from .data_loader import WaferDataset
from .utils import compute_metrics, save_confusion_matrix

def evaluate():
    class_names = ["bridge","open","crack","cmp","ler","via","clean","other"]
    class_to_idx = {c:i for i,c in enumerate(class_names)}

    test_dataset = WaferDataset("dataset/test", class_to_idx, train=False)
    loader = DataLoader(test_dataset, batch_size=32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PRISMX().to(device)
    model.load_state_dict(torch.load("models/prismx_fp32.pth"))
    model.eval()

    y_true, y_pred = [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(device)
            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            y_true.extend(labels.numpy())
            y_pred.extend(preds)

    report, cm = compute_metrics(y_true, y_pred, class_names)
    save_confusion_matrix(cm, "results/confusion_matrix.png")
    print(report)

if __name__ == "__main__":
    evaluate()
