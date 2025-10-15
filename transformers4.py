import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import Counter
import math
import re
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
import pandas as pd

device = torch.device('cpu')
MAX_SEQ_LEN = 128

class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_seq_len=MAX_SEQ_LEN):
        super().__init__()
        self.pos_embed_matrix = torch.zeros(max_seq_len, d_model, device=device)
        token_pos = torch.arange(0, max_seq_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0)/d_model))
        self.pos_embed_matrix[:, 0::2] = torch.sin(token_pos * div_term)
        self.pos_embed_matrix[:, 1::2] = torch.cos(token_pos * div_term)
        self.pos_embed_matrix = self.pos_embed_matrix.unsqueeze(0).transpose(0, 1)

    def forward(self, x):
        return x + self.pos_embed_matrix[:x.size(0), :]

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model=512, num_heads=8):
        super().__init__()
        assert d_model % num_heads == 0, 'Embedding size not compatible with num heads'
        self.d_v = d_model // num_heads
        self.d_k = self.d_v
        self.num_heads = num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def forward(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        Q = self.W_q(Q).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(K).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(V).view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        weighted_values, attention = self.scale_dot_product(Q, K, V, mask)
        weighted_values = weighted_values.transpose(1, 2).contiguous().view(batch_size, -1, self.num_heads * self.d_k)
        weighted_values = self.W_o(weighted_values)
        return weighted_values, attention

    def scale_dot_product(self, Q, K, V, mask=None):
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attention = F.softmax(scores, dim=-1)
        weighted_values = torch.matmul(attention, V)
        return weighted_values, attention

class PositionFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

    def forward(self, x):
        return self.linear2(F.relu(self.linear1(x)))

class EncoderSubLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = PositionFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attention_score, _ = self.self_attn(x, x, x, mask)
        x = x + self.dropout1(attention_score)
        x = self.norm1(x)
        x = x + self.dropout2(self.ffn(x))
        return self.norm2(x)

class Encoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([EncoderSubLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, mask=None):
        for layer in self.layers:
            x = layer(x, mask)
        return self.norm(x)

class Transformer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, num_layers, input_vocab_size, target_vocab_size, max_len=MAX_SEQ_LEN, dropout=0.1):
        super().__init__()
        self.encoder_embedding = nn.Embedding(input_vocab_size, d_model)
        self.decoder_embedding = nn.Embedding(target_vocab_size, d_model)
        self.pos_embedding = PositionalEmbedding(d_model, max_len)
        self.encoder = Encoder(d_model, num_heads, d_ff, num_layers, dropout)
        self.output_layer = nn.Linear(d_model, target_vocab_size)

    def forward(self, source):
        source_mask = (source != 0).unsqueeze(1).unsqueeze(2)
        source = self.encoder_embedding(source) * math.sqrt(self.encoder_embedding.embedding_dim)
        source = self.pos_embedding(source)
        encoder_output = self.encoder(source, source_mask)
        return self.output_layer(encoder_output)

def preprocess_text(text):
    if not isinstance(text, str):
        text = str(text)
    text = re.sub(r'(\w)([^\w\s])(\w)', r'\1 \2 \3', text.lower())
    tokens = re.findall(r'\b\w+\b', text)
    return tokens

class Vocab:
    def __init__(self, texts, min_freq=1):
        counter = Counter()
        for text in texts:
            counter.update(preprocess_text(text))
        self.itos = ['<PAD>', '<UNK>'] + [tok for tok, freq in counter.items() if freq >= min_freq]
        self.stoi = {tok: idx for idx, tok in enumerate(self.itos)}

    def encode(self, text, max_len=128):
        tokens = preprocess_text(text)
        ids = [self.stoi.get(tok, self.stoi['<UNK>']) for tok in tokens]
        return ids[:max_len] + [0] * (max_len - len(ids))

class AuthorDataset(Dataset):
    def __init__(self, texts, labels, vocab):
        self.vocab = vocab
        self.texts = texts
        self.labels = labels

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        source_ids = self.vocab.encode(self.texts[idx])
        return torch.tensor(source_ids), torch.tensor(self.labels[idx])

class TransformerClassifier(nn.Module):
    def __init__(self, base_transformer, d_model, num_classes):
        super().__init__()
        self.transformer = base_transformer
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(self, source):
        source_mask = (source != 0).unsqueeze(1).unsqueeze(2)
        x = self.transformer.encoder_embedding(source) * math.sqrt(self.transformer.encoder_embedding.embedding_dim)
        x = self.transformer.pos_embedding(x)
        x = self.transformer.encoder(x, source_mask)
        x = x.mean(dim=1)
        return self.classifier(x)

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

def main():
    df = pd.read_csv("dataset.csv", encoding="utf-8")
    df = df.dropna(subset=["texto", "clase"])
    df["texto"] = df["texto"].astype(str)

    label_map = {"IA": 0, "Humano": 1}
    texts = df["texto"].tolist()
    labels = df["clase"].map(label_map).tolist()
    num_classes = len(set(labels))

    vocab = Vocab(texts)
    dataset = AuthorDataset(texts, labels, vocab)
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True)

    base_transformer = Transformer(
        d_model=128, num_heads=4, d_ff=256, num_layers=2,
        input_vocab_size=len(vocab.itos), target_vocab_size=len(vocab.itos)
    )
    model = TransformerClassifier(base_transformer, d_model=128, num_classes=num_classes).to(device)

    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(10):
        loss = train(model, dataloader, optimizer, criterion, device)
        acc = evaluate(model, dataloader, device)
        print(f"Epoch {epoch+1}: Loss = {loss:.4f}, Accuracy = {acc:.4f}")

    # === Guardar covariables y tipos ===
    print("\n=== Generando archivo 'covariables_info.txt' con información de textos y codificaciones ===")
    with open("covariables_info.txt", "w", encoding="utf-8") as f:
        f.write("=== Información de Covariables ===\n")
        f.write(f"Número total de textos: {len(texts)}\n\n")

        for i in range(min(100, len(texts))):
            original = texts[i]
            codificado = vocab.encode(original)
            f.write(f"[Texto {i+1} (original)] {original}\n")
            f.write(f"[Texto {i+1} (codificado)] {codificado}\n")
            f.write(f"Tipo original: {type(original)}, Tipo codificado: {type(codificado[0])}\n")
            f.write("-" * 80 + "\n")

        f.write("\n=== Información del Vocabulario ===\n")
        f.write(f"Tamaño del vocabulario: {len(vocab.itos)} tokens\n")
        f.write("Primeros 50 tokens:\n")
        f.write(", ".join(vocab.itos[:50]) + "\n")

    print("Archivo 'covariables_info.txt' generado exitosamente.")

if __name__ == "__main__":
    main()
