import os
import pandas as pd

# Directorios donde están los archivos
carpeta_ia = "ia"
carpeta_humano = "humano"

# Lista para guardar los datos
data = []

# Leer archivos generados por IA
for nombre_archivo in os.listdir(carpeta_ia):
    ruta = os.path.join(carpeta_ia, nombre_archivo)
    if ruta.endswith(".txt"):
        with open(ruta, "r", encoding="utf-8") as f:
            contenido = f.read()
            data.append({"texto": contenido, "clase": "IA"})

# Leer archivos escritos por humanos
for nombre_archivo in os.listdir(carpeta_humano):
    ruta = os.path.join(carpeta_humano, nombre_archivo)
    if ruta.endswith(".txt"):
        with open(ruta, "r", encoding="utf-8") as f:
            contenido = f.read()
            data.append({"texto": contenido, "clase": "Humano"})

# Crear el DataFrame
df = pd.DataFrame(data)

# Guardar en un CSV con comillas para los textos largos
df.to_csv("dataset.csv", index=False, encoding="utf-8", quoting=1)

print("✅ Dataset generado exitosamente como 'dataset.csv'")
