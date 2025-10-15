import torch
import torch.nn.functional as F

def predecir_texto(texto, modelo, vocab, device):
    modelo.eval()
    tokens = vocab.encode(texto)
    entrada = torch.tensor([tokens]).to(device)
    with torch.no_grad():
        salida = modelo(entrada)
        probabilidades = F.softmax(salida, dim=1)
        pred_clase = torch.argmax(probabilidades, dim=1).item()
        confianza = probabilidades[0, pred_clase].item()
    return pred_clase, confianza