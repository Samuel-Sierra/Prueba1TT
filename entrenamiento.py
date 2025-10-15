from modelo import Transformer, TransformerClassifier, Vocab, AuthorDataset, device
import torch
import pandas as pd
from torch.utils.data import Dataset, DataLoader
import pickle
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
#Entrenamiento

def train(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    for source, label in dataloader:
        source, label = source.to(device), label.to(device)
        optimizer.zero_grad()
        outputs = model(source)
        loss = criterion(outputs, label)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)

# Evaluación
def evaluate(model, dataloader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for source, label in dataloader:
            source, label = source.to(device), label.to(device)
            outputs = model(source)
            predictions = torch.argmax(outputs, dim=1)
            correct += (predictions == label).sum().item()
            total += label.size(0)
    return correct / total

from sklearn.metrics import classification_report

def print_classification_report(model, dataloader, device, class_names):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for source, label in dataloader:
            source = source.to(device)
            outputs = model(source)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(label.numpy())
    
    report = classification_report(all_labels, all_preds, target_names=class_names)
    print(report)

from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

def plot_roc_curve(model, dataloader, device):
    model.eval()
    all_probs = []
    all_labels = []

    with torch.no_grad():
        for source, label in dataloader:
            source = source.to(device)
            output = model(source)
            probs = F.softmax(output, dim=1)[:, 1].cpu().numpy()
            all_probs.extend(probs)
            all_labels.extend(label.numpy())

    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    
    plt.figure()
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.show()


def main():
    df = pd.read_csv("dataset.csv", encoding="utf-8")
    df = df.dropna(subset=["texto", "clase"])
    df["texto"] = df["texto"].astype(str)

    label_map = {"IA": 0, "Humano": 1}
    texts = df["texto"].tolist()
    labels = df["clase"].map(label_map).tolist()
    num_classes = len(set(labels))

    #se genera el vocabulario
    vocab = Vocab(texts)
    #se etiquetan las clases
    dataset = AuthorDataset(texts, labels, vocab)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    #se instancia el transformer
    base_transformer = Transformer(
        d_model=128, num_heads=4, d_ff=256, num_layers=2,
        input_vocab_size=len(vocab.itos), target_vocab_size=len(vocab.itos)
    )

    #se indica las clases al transformer para que aprenda a clasificar 
    model = TransformerClassifier(base_transformer, d_model=128, num_classes=num_classes).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    #entrenamiento y evaluación a través de 10 épcoas
    for epoch in range(10):
        loss = train(model, dataloader, optimizer, criterion, device)
        acc = evaluate(model, dataloader, device)
        print(f"Epoch {epoch+1}: Loss = {loss:.4f}, Accuracy = {acc:.4f}")

    print_classification_report(model, dataloader, 'cpu', ['IA', 'Humano'])
    plot_roc_curve(model, dataloader, 'cpu')
    #se salva el vocabulario y el modelo para ser implementados en la página web (portabilidad)
    with open("vocab.pkl", "wb") as f:
        pickle.dump(vocab, f)

    torch.save(model.state_dict(), "modelo_state.pth")
    
if __name__ == "__main__":
    main()