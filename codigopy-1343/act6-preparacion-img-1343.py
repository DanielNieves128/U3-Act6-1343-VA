import cv2
import numpy as np
import os
import csv
# ==========================================
# DATOS DEL PROYECTO
# Daniel Nieves
# CBTIS 128
# Especialidad: Inteligencia Artificial
# Asignatura: Soluciona problemas de Vision Artificial
# Numero de lista: 45
# Pareja: Amarillo y Verde
# ==========================================
# 1. CONFIGURACION INICIAL
carpeta_original = "img-originales-1343"
carpeta_preparadas = "img-preparadas-1343"
carpeta_resultados = "resultados-img-1343"
ANCHO = 224
ALTO = 224
categorias = ["amarillo", "verde"]
# Crear carpetas de resultados
os.makedirs(carpeta_preparadas, exist_ok=True)
os.makedirs(carpeta_resultados, exist_ok=True)
reporte = []
procesadas = 0
aprobadas = 0
# ==========================================
# 2. PROCESAMIENTO DE IMAGENES
# ==========================================
print("\nINICIANDO PREPARACION DE IMAGENES")
print("=" * 50)
for categoria in categorias:
    ruta_origen = os.path.join(
        carpeta_original, categoria
    )
    ruta_destino = os.path.join(
        carpeta_preparadas, categoria
    )
    os.makedirs(ruta_destino, exist_ok=True)
    if not os.path.exists(ruta_origen):
        print("No existe la carpeta:", ruta_origen)
        continue
    archivos = os.listdir(ruta_origen)
    for archivo in archivos:
        # Comprobar formatos permitidos
        if not archivo.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp")
        ):
            continue
        ruta = os.path.join(ruta_origen, archivo)
        nombre = os.path.splitext(archivo)[0]
        print("\nProcesando:", archivo)
        # 3. LEER IMAGEN
        imagen = cv2.imread(ruta)
        if imagen is None:
            print("ERROR: No se pudo leer la imagen")
            reporte.append([
                categoria, archivo, "ERROR",
                "-", "-", "-", "-", "-", "REVISAR"
            ])
            continue
        procesadas += 1
        alto_original, ancho_original, canales = imagen.shape
        print("Dimensiones originales:",
              ancho_original, "x", alto_original)
        print("Canales de color:", canales)
        print("Formato original:",
              os.path.splitext(archivo)[1])
        # 4. REDIMENSIONAR IMAGEN
        imagen_redimensionada = cv2.resize(
            imagen,
            (ANCHO, ALTO),
            interpolation=cv2.INTER_AREA
        )
        print("Dimensiones nuevas:",
              ANCHO, "x", ALTO)
        # 5. CONVERTIR A FORMATO JPG
        ruta_jpg = os.path.join(
            ruta_destino, nombre + ".jpg"
        )
        guardado_jpg = cv2.imwrite(
            ruta_jpg, imagen_redimensionada
        )
        # 6. NORMALIZAR PIXELES
        imagen_normalizada = (
            imagen_redimensionada.astype(np.float32) / 255.0
        )
        valor_minimo = float(np.min(imagen_normalizada))
        valor_maximo = float(np.max(imagen_normalizada))
        print("Valor minimo:", round(valor_minimo, 3))
        print("Valor maximo:", round(valor_maximo, 3))
        # Guardar matriz normalizada
        ruta_npy = os.path.join(
            ruta_destino, nombre + ".npy"
        )
        np.save(ruta_npy, imagen_normalizada)
        # 7. EVALUAR RESULTADOS
        dimensiones_correctas = (
            imagen_redimensionada.shape[0] == ALTO
            and imagen_redimensionada.shape[1] == ANCHO
        )
        normalizacion_correcta = (
            valor_minimo >= 0.0
            and valor_maximo <= 1.0
        )
        archivos_correctos = (
            guardado_jpg
            and os.path.isfile(ruta_npy)
        )
        if (dimensiones_correctas
                and normalizacion_correcta
                and archivos_correctos):
            estado = "APROBADA"
            aprobadas += 1
            print("EVALUACION: APROBADA")
        else:
            estado = "REVISAR"
            print("EVALUACION: REVISAR")
        # Guardar informacion para el reporte
        reporte.append([
            categoria,
            archivo,
            "OK",
            ancho_original,
            alto_original,
            ANCHO,
            ALTO,
            round(valor_minimo, 3),
            round(valor_maximo, 3),
            estado
        ])
# ==========================================
# 8. GENERAR REPORTE CSV
# ==========================================
ruta_reporte = os.path.join(
    carpeta_resultados,
    "reporte_preparacion.csv"
)
with open(
    ruta_reporte,
    "w",
    newline="",
    encoding="utf-8"
) as archivo_csv:
    escritor = csv.writer(archivo_csv)
    escritor.writerow([
        "Categoria",
        "Archivo original",
        "Lectura",
        "Ancho original",
        "Alto original",
        "Ancho preparado",
        "Alto preparado",
        "Valor minimo",
        "Valor maximo",
        "Evaluacion"
    ])
    escritor.writerows(reporte)
# ==========================================
# 9. RESUMEN FINAL
# ==========================================
print("\n")
print("=" * 50)
print("RESUMEN DE LA PRACTICA")
print("=" * 50)
print("Imagenes procesadas:", procesadas)
print("Imagenes aprobadas:", aprobadas)
print("Imagenes por revisar:", procesadas - aprobadas)
print("\nPareja de palabras: AMARILLO Y VERDE")
print("\nReporte generado en:")
print(ruta_reporte)
print("\nPRACTICA FINALIZADA")