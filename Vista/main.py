from fastapi import FastAPI, Form, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.requests import Request
from fastapi.templating import Jinja2Templates
import fitz
import re
import pickle
from modelo import TransformerClassifier, Transformer, PositionalEmbedding, MultiHeadAttention, Encoder, Vocab, PositionFeedForward, EncoderSubLayer, device, MAX_SEQ_LEN
from predic import predecir_texto

from modelo import Transformer, TransformerClassifier, Vocab
import torch

#se recoge el modelo entrenado con anterioridad
with open("vocab.pkl", "rb") as f:
    vocab = pickle.load(f)

base_transformer = Transformer(
    d_model=128, num_heads=4, d_ff=256, num_layers=2,
    input_vocab_size=len(vocab.itos), target_vocab_size=len(vocab.itos)
)
modelo = TransformerClassifier(base_transformer, d_model=128, num_classes=2)

modelo.load_state_dict(torch.load("modelo_state.pth", map_location="cpu"))
modelo.eval()

label_map_inv = {0: "IA", 1: "Humano"}

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Función de extracción y limpieza, mismo preprocesamiento
def extraer_texto_pdf(file_bytes: bytes) -> str:
    with fitz.open(stream=file_bytes, filetype="pdf") as doc:
        texto = ""
        for pagina in doc:
            texto += pagina.get_text()
        texto = re.sub(r'(\w)([^\w\s])(\w)', r'\1 \2 \3', texto.lower())
        return texto.strip()

#el html se implementa con ayuda de jinja2
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request, "resultado": None})

#endpoint que recoge un archivo pdf para ser clasificado y devuelve el porcentaje de cercanía
@app.post("/upload", response_class=HTMLResponse)
async def upload_file(request: Request, file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        return templates.TemplateResponse("index.html", {
            "request": request,
            "resultado": "Error: Solo se aceptan archivos PDF"
        })

    file_bytes = await file.read()
    texto = extraer_texto_pdf(file_bytes)
    device = 'cpu'
    try:
        prediccion, confianza = predecir_texto(texto, modelo, vocab, device)
        clase = label_map_inv.get(prediccion, "Desconocido")
        resultado = f"Es {confianza:.2%} probable que tu documento este hecho con chatGPT."
    except Exception as e:
        resultado = f"Error en la predicción: {e}"

    return templates.TemplateResponse("index.html", {
        "request": request,
        "resultado": resultado
    })
