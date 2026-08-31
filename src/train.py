"""Training & evaluation loop."""
import torch
import torch.nn as nn

from dataset import get_loaders
from model import CarCNN


def train_one_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss, correct, n = 0.0, 0, 0
    for imgs, labels in loader:
        optimizer.zero_grad()
        logits = model(imgs)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        n += labels.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for imgs, labels in loader:
        logits = model(imgs)
        loss = criterion(logits, labels)
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(1) == labels).sum().item()
        n += labels.size(0)
    return total_loss / n, correct / n


def main(model=None, epochs=20, lr=1e-3, batch_size=64):
    train_loader, val_loader, test_loader, classes = get_loaders(batch_size)
    model = model or CarCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val, best_state, bad = 0.0, None, 0
    for epoch in range(epochs):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer)
        va_loss, va_acc = evaluate(model, val_loader, criterion)
        print(f"epoch {epoch + 1:2d} | "
                f"train loss {tr_loss:.3f} acc {tr_acc:.3f} | "
                f"val   loss {va_loss:.3f} acc {va_acc:.3f}")

        if va_acc > best_val:
            best_val, bad = va_acc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 3:
                print("early stop")
                break

    model.load_state_dict(best_state)
    torch.save(best_state, "car_cnn.pth")
    print(f"model saved -> car_cnn.pth (best val acc: {best_val:.3f})")
    return model, (train_loader, val_loader, test_loader, classes)


if __name__ == "__main__":
    main()