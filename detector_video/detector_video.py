# ============================================================================
# LIBRERÍAS
# ============================================================================
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
import cv2
import numpy as np
import os
import pandas as pd
from datetime import datetime
import easyocr
from collections import deque
from sklearn.model_selection import train_test_split
import json
import re

print("Librerias cargadas")
print("TensorFlow: " + str(tf.__version__))

# ============================================================================
# CONFIGURACIÓN GLOBAL
# ============================================================================
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.5
IOU_THRESHOLD = 0.4

# Rutas
MODEL_PATH = 'modelo_detector_placas_video.h5'
DATASET_DIR = 'dataset_placas'
RESULTS_DIR = 'resultados'

# OCR
reader = None

# Historial
DETECTION_HISTORY = deque(maxlen=30)

print("Configuracion lista")

# ============================================================================
# CREAR CARPETAS
# ============================================================================
def crear_carpetas():
    """Crea estructura de carpetas"""
    carpetas = [
        DATASET_DIR,
        DATASET_DIR + '/imagenes',
        DATASET_DIR + '/anotaciones',
        RESULTS_DIR,
        RESULTS_DIR + '/placas',
        RESULTS_DIR + '/videos_procesados',
        RESULTS_DIR + '/registros'
    ]
    
    for carpeta in carpetas:
        os.makedirs(carpeta, exist_ok=True)
    
    print("Carpetas creadas")

# ============================================================================
# DETECTAR COLOR AMARILLO (PLACAS COLOMBIANAS)
# ============================================================================
def detectar_region_amarilla(frame):
    """
    Detecta regiones amarillas en el frame (placas colombianas)
    Retorna lista de bounding boxes candidatos
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    
    # Rangos de color amarillo para placas colombianas (mejorados para mayor precisión)
    # Amarillo claro y amarillo intenso con rangos más amplios
    lower_yellow1 = np.array([15, 70, 70])
    upper_yellow1 = np.array([35, 255, 255])
    
    lower_yellow2 = np.array([18, 90, 90])
    upper_yellow2 = np.array([32, 255, 255])
    
    # Rango adicional para capturar variaciones de iluminación
    lower_yellow3 = np.array([20, 50, 50])
    upper_yellow3 = np.array([30, 255, 255])
    
    # Crear máscaras (mejoradas con más rangos)
    mask1 = cv2.inRange(hsv, lower_yellow1, upper_yellow1)
    mask2 = cv2.inRange(hsv, lower_yellow2, upper_yellow2)
    mask3 = cv2.inRange(hsv, lower_yellow3, upper_yellow3)
    mask = cv2.bitwise_or(mask1, mask2)
    mask = cv2.bitwise_or(mask, mask3)
    
    # Operaciones morfológicas mejoradas para limpiar y conectar regiones
    kernel_close = np.ones((7,7), np.uint8)
    kernel_open = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    
    # Encontrar contornos
    contornos, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    candidatos = []
    
    for contorno in contornos:
        area = cv2.contourArea(contorno)
        
        # Filtrar por área (placas tienen cierto tamaño) - ajustado para webcam
        if area > 300 and area < 100000:
            x, y, w, h = cv2.boundingRect(contorno)
            
            # Filtrar por aspect ratio (placas son rectangulares)
            aspect_ratio = w / float(h)
            if 1.5 < aspect_ratio < 5.0:
                candidatos.append((x, y, x+w, y+h, area))
    
    # Ordenar por área (más grandes primero)
    candidatos.sort(key=lambda x: x[4], reverse=True)
    
    return candidatos[:5]  # Máximo 5 candidatos

# ============================================================================
# LEER ANOTACIONES DESDE CSV
# ============================================================================
def leer_anotaciones_csv(csv_path):
    """Lee anotaciones desde archivo CSV"""
    print("\nLeyendo anotaciones desde CSV: " + csv_path)
    
    try:
        df = pd.read_csv(csv_path)
        print("CSV cargado correctamente")
        print("Columnas encontradas: " + str(list(df.columns)))
        print("Total de filas: " + str(len(df)))
        
        anotaciones = {}
        
        # Detectar formato del CSV
        columnas = [c.lower() for c in df.columns]
        
        # Formato COCO (xmin, ymin, xmax, ymax)
        if 'xmin' in columnas and 'ymin' in columnas:
            print("Formato detectado: COCO (xmin, ymin, xmax, ymax)")
            
            for _, row in df.iterrows():
                filename = str(row['filename'])
                xmin = float(row['xmin'])
                ymin = float(row['ymin'])
                xmax = float(row['xmax'])
                ymax = float(row['ymax'])
                
                # Convertir a formato normalizado
                img_path = os.path.join(DATASET_DIR + '/imagenes', filename)
                if os.path.exists(img_path):
                    img = cv2.imread(img_path)
                    h, w = img.shape[:2]
                else:
                    w, h = 640, 480
                
                x_center = ((xmin + xmax) / 2) / w
                y_center = ((ymin + ymax) / 2) / h
                width = (xmax - xmin) / w
                height = (ymax - ymin) / h
                
                anotaciones[filename] = [x_center, y_center, width, height, 1]
        
        # Formato YOLO o simple (ya normalizado)
        else:
            print("Formato detectado: YOLO/Normalizado")
            
            for _, row in df.iterrows():
                filename = str(row.iloc[0])
                x_center = float(row.iloc[1])
                y_center = float(row.iloc[2])
                width = float(row.iloc[3])
                height = float(row.iloc[4])
                tiene_placa = float(row.iloc[5]) if len(row) > 5 else 1
                
                anotaciones[filename] = [x_center, y_center, width, height, tiene_placa]
        
        print("Anotaciones procesadas: " + str(len(anotaciones)))
        return anotaciones
    
    except Exception as e:
        print("ERROR al leer CSV: " + str(e))
        return None

# ============================================================================
# LEER ANOTACIONES DESDE ARCHIVOS TXT
# ============================================================================
def leer_anotaciones_txt(anotaciones_dir):
    """Lee anotaciones desde archivos .txt individuales"""
    print("\nLeyendo anotaciones desde archivos TXT en: " + anotaciones_dir)
    
    anotaciones = {}
    archivos_txt = [f for f in os.listdir(anotaciones_dir) if f.endswith('.txt')]
    
    print("Archivos .txt encontrados: " + str(len(archivos_txt)))
    
    for archivo_txt in archivos_txt:
        txt_path = os.path.join(anotaciones_dir, archivo_txt)
        nombre_imagen = archivo_txt.replace('.txt', '.jpg')
        
        if not os.path.exists(os.path.join(DATASET_DIR + '/imagenes', nombre_imagen)):
            nombre_imagen = archivo_txt.replace('.txt', '.png')
        
        try:
            with open(txt_path, 'r') as f:
                linea = f.read().strip()
                if linea:
                    partes = linea.split()
                    if len(partes) >= 4:
                        x = float(partes[0])
                        y = float(partes[1])
                        w = float(partes[2])
                        h = float(partes[3])
                        tiene_placa = float(partes[4]) if len(partes) > 4 else 1
                        
                        anotaciones[nombre_imagen] = [x, y, w, h, tiene_placa]
        except Exception as e:
            print("Error leyendo " + archivo_txt + ": " + str(e))
    
    print("Anotaciones procesadas: " + str(len(anotaciones)))
    return anotaciones

# ============================================================================
# CARGAR DATASET
# ============================================================================
def cargar_dataset():
    """Carga el dataset completo"""
    print("\n" + "="*70)
    print("CARGANDO DATASET")
    print("="*70)
    
    imagenes_dir = DATASET_DIR + '/imagenes'
    
    if not os.path.exists(imagenes_dir):
        print("ERROR: No existe la carpeta " + imagenes_dir)
        return None, None
    
    archivos_img = [f for f in os.listdir(imagenes_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
    
    if len(archivos_img) == 0:
        print("\nERROR: No hay imagenes en " + imagenes_dir)
        return None, None
    
    print("Encontradas " + str(len(archivos_img)) + " imagenes")
    
    # Intentar leer anotaciones desde CSV
    anotaciones = None
    csv_files = [f for f in os.listdir(DATASET_DIR) if f.endswith('.csv')]
    
    if len(csv_files) > 0:
        csv_path = os.path.join(DATASET_DIR, csv_files[0])
        anotaciones = leer_anotaciones_csv(csv_path)
    
    # Si no hay CSV, intentar desde archivos TXT
    if anotaciones is None:
        anotaciones_dir = DATASET_DIR + '/anotaciones'
        if os.path.exists(anotaciones_dir):
            anotaciones = leer_anotaciones_txt(anotaciones_dir)
    
    if anotaciones is None or len(anotaciones) == 0:
        print("\nERROR: No se encontraron anotaciones")
        return None, None
    
    # Cargar imágenes con sus anotaciones
    imagenes = []
    etiquetas = []
    
    print("\nCargando imagenes...")
    contador = 0
    
    for archivo in archivos_img:
        if archivo in anotaciones:
            img_path = os.path.join(imagenes_dir, archivo)
            img = cv2.imread(img_path)
            
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img.astype('float32') / 255.0
                
                imagenes.append(img)
                etiquetas.append(anotaciones[archivo])
                contador += 1
        else:
            img_path = os.path.join(imagenes_dir, archivo)
            img = cv2.imread(img_path)
            
            if img is not None:
                img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
                img = img.astype('float32') / 255.0
                
                imagenes.append(img)
                etiquetas.append([0, 0, 0, 0, 0])
                contador += 1
    
    if len(imagenes) == 0:
        print("\nERROR: No se pudieron cargar imagenes")
        return None, None
    
    X = np.array(imagenes)
    y = np.array(etiquetas)
    
    print("\nDataset cargado correctamente:")
    print("  - Total imagenes: " + str(len(X)))
    print("  - Con placas: " + str(int(np.sum(y[:, 4] == 1))))
    print("  - Sin placas: " + str(int(np.sum(y[:, 4] == 0))))
    
    return X, y

# ============================================================================
# CREAR MODELO
# ============================================================================
def crear_modelo_deteccion():
    """Crea CNN para detección de placas"""
    print("\n" + "="*70)
    print("CREANDO MODELO CNN")
    print("="*70)
    
    input_layer = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    
    x = layers.Conv2D(32, 3, padding='same', activation='relu')(input_layer)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    
    x = layers.Conv2D(64, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    
    x = layers.Conv2D(128, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D(2)(x)
    
    x = layers.Conv2D(256, 3, padding='same', activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)
    
    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    output = layers.Dense(5, activation='sigmoid')(x)
    
    modelo = models.Model(inputs=input_layer, outputs=output)
    
    modelo.compile(
        optimizer='adam',
        loss='mse',
        metrics=['mae']
    )
    
    print("\nModelo creado correctamente")
    modelo.summary()
    
    return modelo

# ============================================================================
# ENTRENAR
# ============================================================================
def entrenar_modelo(modelo, X, y, epochs=20):
    """Entrena el modelo"""
    print("\n" + "="*70)
    print("ENTRENANDO MODELO")
    print("="*70)
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("\nDivision del dataset:")
    print("  - Entrenamiento: " + str(len(X_train)))
    print("  - Validacion: " + str(len(X_val)))
    
    callbacks = [
        keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(patience=3, factor=0.5)
    ]
    
    print("\nEntrenando por " + str(epochs) + " epocas...\n")
    
    historia = modelo.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=16,
        callbacks=callbacks,
        verbose=1
    )
    
    print("\nEntrenamiento completado")
    return historia, modelo

# ============================================================================
# DETECTAR EN FRAME CON FILTRO DE COLOR
# ============================================================================
def detectar_placa_en_frame(modelo, frame):
    """
    Detecta placa en un frame usando detección de color amarillo primero
    """
    # PASO 1: Detectar regiones amarillas
    candidatos_amarillos = detectar_region_amarilla(frame)
    
    if len(candidatos_amarillos) == 0:
        return False, None, 0.0
    
    mejor_bbox = None
    mejor_conf = 0.0
    
    # PASO 2: Verificar cada candidato amarillo con la CNN
    for x1, y1, x2, y2, area in candidatos_amarillos:
        # Extraer región
        roi = frame[y1:y2, x1:x2]
        
        if roi.size == 0:
            continue
        
        # Preparar para CNN
        img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)
        
        # Predicción
        pred = modelo.predict(img, verbose=0)[0]
        confidence = pred[4]
        
        if confidence > mejor_conf:
            mejor_conf = confidence
            mejor_bbox = (x1, y1, x2, y2)
    
    if mejor_conf < CONFIDENCE_THRESHOLD:
        return False, None, mejor_conf
    
    return True, mejor_bbox, mejor_conf

# ============================================================================
# OCR COMPLETO - MUESTRA TODOS LOS VALORES
# ============================================================================
def leer_placa_ocr_completo(frame, bbox):
    """
    Lee los valores de la placa utilizando un pipeline de OCR optimizado
    (más rápido y enfocado únicamente en caracteres alfanuméricos).
    """
    global reader
    
    if bbox is None:
        return "", 0.0, []
    
    if reader is None:
        print("Inicializando EasyOCR...")
        reader = easyocr.Reader(['es', 'en'], gpu=False)
    
    try:
        x1, y1, x2, y2 = bbox
    except (TypeError, ValueError):
        return "", 0.0, []
    
    if x2 <= x1 or y2 <= y1:
        return "", 0.0, []
    
    placa_roi = frame[y1:y2, x1:x2]
    if placa_roi.size == 0:
        return "", 0.0, []
    
    try:
        # Reescalar a un ancho máximo para acelerar el OCR sin perder información
        altura, ancho = placa_roi.shape[:2]
        max_ancho = 320
        if ancho > max_ancho:
            escala = max_ancho / float(ancho)
            placa_roi = cv2.resize(placa_roi, None, fx=escala, fy=escala, interpolation=cv2.INTER_AREA)
        
        placa_gray = cv2.cvtColor(placa_roi, cv2.COLOR_BGR2GRAY)
        
        # Mejorar contraste y nitidez para mejor OCR
        # Aplicar CLAHE (Contrast Limited Adaptive Histogram Equalization) para mejorar contraste
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        placa_gray = clahe.apply(placa_gray)
        
        # Suavizado mejorado para reducir ruido y realzar bordes
        placa_gray = cv2.bilateralFilter(placa_gray, d=9, sigmaColor=75, sigmaSpace=75)
        
        # Aplicar sharpening para mejorar definición de caracteres
        kernel_sharpen = np.array([[-1,-1,-1],
                                   [-1, 9,-1],
                                   [-1,-1,-1]])
        placa_gray = cv2.filter2D(placa_gray, -1, kernel_sharpen)
        
        # Umbral adaptativo mejorado para resaltar caracteres
        placa_thresh = cv2.adaptiveThreshold(
            placa_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 15, 10
        )
        
        # Ejecutar OCR con parámetros optimizados para mejor lectura
        resultados = reader.readtext(
            placa_thresh,
            detail=1,
            allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
            paragraph=False,
            width_ths=0.6,  # Más permisivo para capturar caracteres
            height_ths=0.6  # Más permisivo para capturar caracteres
        )
        
        if not resultados:
            return "", 0.0, []
        
        textos_detectados = []
        for _, texto, confianza in resultados:
            texto = texto.strip().upper()
            if texto and confianza > 0.25:
                textos_detectados.append({
                    'texto': texto,
                    'confianza': confianza
                })
        
        if not textos_detectados:
            return "", 0.0, []
        
        texto_completo = " ".join([t['texto'] for t in textos_detectados])
        confianza_promedio = float(np.mean([t['confianza'] for t in textos_detectados]))
        
        return texto_completo, confianza_promedio, textos_detectados
    
    except Exception as e:
        print("Error en OCR: " + str(e))
        return "", 0.0, []

# ============================================================================
# VALIDAR PLACA
# ============================================================================
def limpiar_texto_placa(texto_crudo: str) -> str:
    """Normaliza el texto detectado para extraer exactamente 7 caracteres de la placa (letras, números o espacios)."""
    if not texto_crudo:
        return ""
    
    texto = texto_crudo.upper()
    # Eliminar caracteres que no sean letras, números o espacios
    texto = re.sub(r'[^A-Z0-9\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    
    if not texto:
        return ""
    
    # Extraer solo letras y números (sin espacios)
    texto_sin_espacios = re.sub(r'[^A-Z0-9]', '', texto)
    
    # Si tiene exactamente 6 caracteres alfanuméricos, formatear como 'ABC 123' (7 caracteres total)
    if len(texto_sin_espacios) == 6:
        placa = texto_sin_espacios[:3] + " " + texto_sin_espacios[3:]
        return placa.strip()
    
    # Si tiene más de 6, tomar los primeros 6 y formatear
    if len(texto_sin_espacios) > 6:
        texto_sin_espacios = texto_sin_espacios[:6]
        placa = texto_sin_espacios[:3] + " " + texto_sin_espacios[3:]
        return placa.strip()
    
    # Si tiene menos de 6, no es válida
    return ""


def es_placa_valida(texto_placa: str) -> bool:
    """Verifica si una placa tiene exactamente 7 caracteres (letras, números o espacios)"""
    if not texto_placa or texto_placa.strip() == '':
        return False
    
    # Filtrar textos que contengan palabras del sistema/interfaz
    texto_lower = texto_placa.lower()
    palabras_sistema = ['buscando', 'color', 'amarillo', 'detectada', 'placa', 'placas', 
                       'presiona', 'candidatos', 'candidato', 'deteccion', 'detecciones']
    
    for palabra in palabras_sistema:
        if palabra in texto_lower:
            return False
    
    # Debe tener exactamente 7 caracteres (incluyendo el espacio)
    if len(texto_placa) != 7:
        return False
    
    # Permitir solo letras (a-z, A-Z), números (0-9) y espacios
    for char in texto_placa:
        if not (char.isalnum() or char.isspace()):
            return False
    
    # Debe tener exactamente 6 caracteres alfanuméricos y 1 espacio (formato: ABC 123)
    texto_sin_espacios = re.sub(r'[^A-Z0-9]', '', texto_placa.upper())
    if len(texto_sin_espacios) != 6:
        return False
    
    # Verificar que el espacio esté en la posición correcta (posición 3 o 4)
    if texto_placa[3] != ' ' and texto_placa[4] != ' ':
        return False
    
    return True

# ============================================================================
# VERIFICAR DUPLICADOS
# ============================================================================
def es_duplicado(bbox, texto):
    """Verifica si es duplicado"""
    for hist_bbox, hist_texto in DETECTION_HISTORY:
        x1, y1, x2, y2 = bbox
        hx1, hy1, hx2, hy2 = hist_bbox
        
        xi1 = max(x1, hx1)
        yi1 = max(y1, hy1)
        xi2 = min(x2, hx2)
        yi2 = min(y2, hy2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        box1_area = (x2 - x1) * (y2 - y1)
        box2_area = (hx2 - hx1) * (hy2 - hy1)
        union_area = box1_area + box2_area - inter_area
        
        iou = inter_area / union_area if union_area > 0 else 0
        
        if iou > IOU_THRESHOLD and texto == hist_texto:
            return True
    
    return False

# ============================================================================
# AJUSTAR BBOX PARA OCR (VIDEOS)
# ============================================================================
def ajustar_bbox_para_ocr(bbox, frame_shape):
    """
    Recorta la región de la placa para enfocarse en la fila principal de caracteres
    (evitando textos inferiores como ciudades) y elimina bordes externos para
    reducir ruido. Solo se usa durante la detección en video/webcam.
    """
    if bbox is None:
        return None
    
    x1, y1, x2, y2 = bbox
    h, w = frame_shape[:2]
    
    ancho = max(1, x2 - x1)
    alto = max(1, y2 - y1)
    
    # Recortar la parte inferior (ej. textos como "MEDELLIN") quedándonos con ~65% superior
    nuevo_y2 = y1 + int(alto * 0.65)
    nuevo_y2 = min(max(nuevo_y2, y1 + 10), y2)
    
    # Reducir ligeramente los laterales para evitar tornillos o bordes
    margen_x = int(ancho * 0.05)
    nuevo_x1 = max(0, x1 + margen_x)
    nuevo_x2 = min(w - 1, x2 - margen_x)
    
    # Validar
    if nuevo_x2 <= nuevo_x1 or nuevo_y2 <= y1:
        return bbox
    
    return (nuevo_x1, y1, nuevo_x2, nuevo_y2)

# ============================================================================
# PROCESAR VIDEO MEJORADO
# ============================================================================
def procesar_video(modelo, video_source=0, guardar_video=False):
    """Procesa video con detección por color y rectángulo siempre visible"""
    print("\n" + "="*70)
    print("PROCESANDO VIDEO")
    print("="*70)
    
    es_video_archivo = isinstance(video_source, str)
    
    if es_video_archivo:
        if not os.path.exists(video_source):
            print("ERROR: El archivo no existe: " + video_source)
            return
    
    cap = cv2.VideoCapture(video_source)
    
    if not cap.isOpened():
        print("ERROR: No se pudo abrir el video")
        return
    
    fps_original = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Reducir velocidad del video: procesar más lento para dar tiempo a detectar
    fps_display = min(15, fps_original)  # Máximo 15 FPS para visualización
    delay_ms = 1 if es_video_archivo else int(1000 / fps_display)  # Delay entre frames
    
    # Ajustar intervalos según fuente (mejorados para mayor precisión)
    deteccion_interval = 1 if es_video_archivo else 1  # Detectar cada frame en webcam
    ocr_interval = 3 if es_video_archivo else 5  # OCR más frecuente para mejor captura
    
    print("\nVideo configurado:")
    print("  - Resolucion: " + str(w) + "x" + str(h))
    print("  - FPS original: " + str(int(fps_original)))
    print("  - FPS procesamiento: " + str(fps_display) + " (reducido para mejor deteccion)")
    
    video_writer = None
    if guardar_video:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = RESULTS_DIR + '/videos_procesados/output_' + timestamp + '.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        video_writer = cv2.VideoWriter(output_path, fourcc, fps_display, (w, h))
        print("  - Guardando en: " + output_path)
    
    # Archivos para guardar todas las detecciones (CSV y JSON para chatbot)
    timestamp_inicio = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_registros_path = RESULTS_DIR + '/registros/detecciones_' + timestamp_inicio + '.csv'
    json_registros_path = RESULTS_DIR + '/registros/detecciones_' + timestamp_inicio + '.json'
    
    # Lista para almacenar todas las detecciones
    todas_detecciones = []
    
    # Diccionario para rastrear la mejor detección por cada placa única
    mejores_placas_por_texto = {}  # {texto_placa: {registro, confianza}}
    
    placas_detectadas = 0
    frame_count = 0
    ultimo_texto_ocr = ""
    ultimo_bbox = None
    ultimos_valores = []
    tiene_placa_actual = False  # Variable para saber si hay placa detectada
    
    print("\nPresiona 'q' para salir, 's' para captura")
    print("Iniciando deteccion por COLOR AMARILLO...")
    print("Registros automaticos activados: " + csv_registros_path)
    print("Registros JSON activados: " + json_registros_path + "\n")
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_count += 1
            frame_display = frame.copy()
            
            # Detectar candidatos amarillos y dibujar SIEMPRE
            candidatos = detectar_region_amarilla(frame)
            if es_video_archivo:
                candidatos = candidatos[:3]
            
            # Dibujar TODOS los candidatos amarillos en verde claro
            for x1, y1, x2, y2, area in candidatos:
                cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 200, 0), 2)
                cv2.putText(frame_display, "Amarillo", (x1, y1-5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 0), 1)
            
            # Detectar placa cada 2 frames (más frecuente para mejor detección)
            if frame_count % deteccion_interval == 0:
                tiene_placa, bbox, conf_deteccion = detectar_placa_en_frame(modelo, frame)
                tiene_placa_actual = tiene_placa
                
                if tiene_placa and bbox is not None:
                    x1, y1, x2, y2 = bbox
                    ultimo_bbox = bbox
                    
                    # Dibujar rectángulo VERDE BRILLANTE para placa confirmada
                    cv2.rectangle(frame_display, (x1, y1), (x2, y2), (0, 255, 0), 4)
                    cv2.putText(frame_display, "PLACA DETECTADA", (x1, y1-10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    
                    # OCR cada N frames (ajustado para mejor detección) y solo si hay placa confirmada
                    if frame_count % ocr_interval == 0 and bbox is not None:
                        bbox_ocr = ajustar_bbox_para_ocr(bbox, frame.shape)
                        texto_completo, conf_ocr, valores_individuales = leer_placa_ocr_completo(frame, bbox_ocr)
                        texto_normalizado = limpiar_texto_placa(texto_completo)
                        
                        # Validar que la placa tenga exactamente 7 caracteres (letras, números o espacios)
                        if (texto_normalizado and 
                            len(texto_normalizado) == 7 and 
                            bbox is not None and
                            es_placa_valida(texto_normalizado)):
                            ultimo_texto_ocr = texto_normalizado
                            ultimos_valores = valores_individuales
                            
                            if not es_duplicado(bbox, texto_normalizado):
                                placas_detectadas += 1
                                DETECTION_HISTORY.append((bbox, texto_normalizado))
                                
                                # Obtener fecha y hora actual
                                fecha_hora_actual = datetime.now()
                                fecha_str = fecha_hora_actual.strftime("%Y-%m-%d")
                                hora_str = fecha_hora_actual.strftime("%H:%M:%S")
                                timestamp_completo = fecha_hora_actual.strftime("%Y-%m-%d %H:%M:%S")
                                
                                # Guardar imagen
                                timestamp = fecha_hora_actual.strftime("%Y%m%d_%H%M%S_%f")
                                img_path = RESULTS_DIR + '/placas/placa_' + timestamp + '.jpg'
                                cv2.imwrite(img_path, frame[y1:y2, x1:x2])
                                
                                # Crear registro de detección
                                registro = {
                                    'numero': placas_detectadas,
                                    'fecha': fecha_str,
                                    'hora': hora_str,
                                    'fecha_hora_completa': timestamp_completo,
                                    'texto_placa': texto_normalizado,
                                    'confianza_ocr': conf_ocr,
                                    'confianza_porcentaje': int(conf_ocr * 100),
                                    'confianza_deteccion': float(conf_deteccion),
                                    'bbox_x1': int(x1),
                                    'bbox_y1': int(y1),
                                    'bbox_x2': int(x2),
                                    'bbox_y2': int(y2),
                                    'imagen_path': img_path,
                                    'valores_individuales': valores_individuales  # Guardar como lista para JSON
                                }
                                
                                # Agregar a la lista de detecciones
                                todas_detecciones.append(registro)
                                
                                # Actualizar mejor placa POR TEXTO (solo entre placas idénticas)
                                texto_placa_limpio = texto_normalizado.strip()
                                if texto_placa_limpio not in mejores_placas_por_texto:
                                    mejores_placas_por_texto[texto_placa_limpio] = {
                                        'registro': registro.copy(),
                                        'confianza': conf_ocr
                                    }
                                else:
                                    # Si ya existe, comparar confianza y mantener la mejor
                                    if conf_ocr > mejores_placas_por_texto[texto_placa_limpio]['confianza']:
                                        mejores_placas_por_texto[texto_placa_limpio] = {
                                            'registro': registro.copy(),
                                            'confianza': conf_ocr
                                        }
                                
                                # Guardar automáticamente en CSV
                                try:
                                    # Preparar datos para CSV (convertir lista a string para CSV)
                                    registros_csv = []
                                    for det in todas_detecciones:
                                        det_csv = det.copy()
                                        det_csv['valores_individuales'] = str(det['valores_individuales'])
                                        registros_csv.append(det_csv)
                                    df_registros = pd.DataFrame(registros_csv)
                                    # Guardar en CSV (sobrescribe cada vez para mantener actualizado)
                                    df_registros.to_csv(csv_registros_path, index=False, encoding='utf-8-sig')
                                except Exception as e:
                                    print("Error guardando registro: " + str(e))
                                
                                # Imprimir solo el texto detectado (sin fecha/hora en tiempo real)
                                print("\n[PLACA #" + str(placas_detectadas) + "] Texto detectado: " + texto_completo + " (" + str(int(conf_ocr * 100)) + "%)")
                                
                                # Guardar automáticamente en JSON también (para chatbot)
                                try:
                                    # Guardar en JSON (leer existente, agregar nuevo, guardar)
                                    if os.path.exists(json_registros_path):
                                        with open(json_registros_path, 'r', encoding='utf-8') as f:
                                            datos_json = json.load(f)
                                    else:
                                        datos_json = {
                                            'metadata': {
                                                'fecha_inicio': timestamp_completo,
                                                'total_detecciones': 0
                                            },
                                            'detecciones': []
                                        }
                                    
                                    datos_json['detecciones'].append(registro)
                                    datos_json['metadata']['total_detecciones'] = len(datos_json['detecciones'])
                                    datos_json['metadata']['ultima_actualizacion'] = timestamp_completo
                                    
                                    with open(json_registros_path, 'w', encoding='utf-8') as f:
                                        json.dump(datos_json, f, indent=2, ensure_ascii=False)
                                except Exception as e:
                                    print("Error guardando registro JSON: " + str(e))
                    
                    # Mostrar texto OCR en pantalla (solo si hay bbox válido)
                    if ultimo_texto_ocr and ultimo_bbox is not None:
                        try:
                            x1, y1, x2, y2 = ultimo_bbox
                            # Fondo semi-transparente para mejor legibilidad
                            texto_y = y1 - 40
                            cv2.rectangle(frame_display, (x1, texto_y-25), (x2, texto_y+5), (0, 0, 0), -1)
                            cv2.putText(frame_display, ultimo_texto_ocr, (x1+5, texto_y-5),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                        except (TypeError, ValueError):
                            pass
                else:
                    # Resetear valores cuando no hay placa
                    ultimo_texto_ocr = ""
                    ultimo_bbox = None
            
            # Información en pantalla
            cv2.putText(frame_display, "Placas detectadas: " + str(placas_detectadas), (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            
            # Solo mostrar "Buscando color AMARILLO..." cuando NO hay placa detectada
            if not tiene_placa_actual:
                cv2.putText(frame_display, "Buscando color AMARILLO...", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            cv2.putText(frame_display, "Candidatos: " + str(len(candidatos)), (10, 85),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(frame_display, "Presiona 'q' para salir", (10, h-20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            
            cv2.imshow('Detector de Placas - Busqueda por COLOR AMARILLO', frame_display)
            
            if video_writer:
                video_writer.write(frame_display)
            
            # Usar delay_ms adaptado a la fuente
            if es_video_archivo:
                key = cv2.waitKey(delay_ms) & 0xFF
            else:
                # Para webcam, mantener fluidez (~33 FPS)
                key = cv2.waitKey(30) & 0xFF
            if key == ord('q'):
                print("\nDeteniendo deteccion...")
                break
            elif key == ord('s'):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                captura_path = RESULTS_DIR + '/placas/captura_' + timestamp + '.jpg'
                cv2.imwrite(captura_path, frame_display)
                print("Captura guardada: " + captura_path)
    
    finally:
        cap.release()
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()
        
        # Guardar registro final completo
        if len(todas_detecciones) > 0:
            try:
                # Guardar CSV (convertir valores_individuales a string para CSV)
                registros_csv_final = []
                for det in todas_detecciones:
                    det_csv = det.copy()
                    det_csv['valores_individuales'] = str(det['valores_individuales'])
                    registros_csv_final.append(det_csv)
                df_registros_final = pd.DataFrame(registros_csv_final)
                df_registros_final.to_csv(csv_registros_path, index=False, encoding='utf-8-sig')
                
                # Guardar JSON final completo para chatbot
                datos_json_final = {
                    'metadata': {
                        'fecha_procesamiento': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        'total_detecciones': len(todas_detecciones),
                        'frames_procesados': frame_count,
                        'video_source': str(video_source)
                    },
                    'detecciones': todas_detecciones.copy()
                }
                
                # Agregar información de las mejores placas por texto al JSON
                if mejores_placas_por_texto:
                    mejores_detecciones = []
                    for texto_placa, info in mejores_placas_por_texto.items():
                        mejores_detecciones.append(info['registro'])
                    datos_json_final['mejores_detecciones_por_placa'] = mejores_detecciones
                    
                    # También mantener la mejor global para compatibilidad
                    mejor_global = max(mejores_placas_por_texto.values(), key=lambda x: x['confianza'])
                    datos_json_final['mejor_deteccion'] = mejor_global['registro'].copy()
                
                with open(json_registros_path, 'w', encoding='utf-8') as f:
                    json.dump(datos_json_final, f, indent=2, ensure_ascii=False)
                
                print("\nRegistro completo guardado:")
                print("  - CSV: " + csv_registros_path)
                print("  - JSON: " + json_registros_path)
            except Exception as e:
                print("Error guardando registro final: " + str(e))
        
        print("\n" + "="*70)
        print("RESUMEN:")
        print("="*70)
        print("  - Frames procesados: " + str(frame_count))
        print("  - Placas detectadas: " + str(placas_detectadas))
        
        # Mostrar solo la mejor placa global (mayor confianza de todas)
        if mejores_placas_por_texto:
            # Encontrar la mejor placa global (mayor confianza de todas)
            mejor_global = max(mejores_placas_por_texto.values(), key=lambda x: x['confianza'])
            mejor_registro = mejor_global['registro']
            
            print("\n  PLACA CON MAYOR CONFIANZA:")
            print("  " + "-"*66)
            print("    - Numero de deteccion: #" + str(mejor_registro['numero']))
            print("    - Fecha: " + mejor_registro['fecha'])
            print("    - Hora: " + mejor_registro['hora'])
            print("    - Texto: " + mejor_registro['texto_placa'])
            print("    - Confianza OCR: " + str(mejor_registro['confianza_porcentaje']) + "%")
            print("    - Confianza deteccion: " + str(int(mejor_registro['confianza_deteccion'] * 100)) + "%")
            print("    - Coordenadas bbox: (" + str(mejor_registro['bbox_x1']) + ", " + str(mejor_registro['bbox_y1']) + 
                  ") -> (" + str(mejor_registro['bbox_x2']) + ", " + str(mejor_registro['bbox_y2']) + ")")
            print("    - Imagen guardada: " + mejor_registro['imagen_path'])
            
            # Mostrar valores individuales si existen
            try:
                valores = mejor_registro['valores_individuales']
                if valores and len(valores) > 0:
                    print("    - Valores individuales detectados:")
                    for idx, valor in enumerate(valores, 1):
                        conf_val = int(valor['confianza'] * 100)
                        print("      " + str(idx) + ". '" + valor['texto'] + "' (confianza: " + str(conf_val) + "%)")
            except Exception as e:
                pass
        else:
            print("\n  - No se detectaron placas con texto valido")
        
        print("\n  - Archivo CSV: " + csv_registros_path)
        print("  - Archivo JSON: " + json_registros_path)
        print("="*70 + "\n")

# ============================================================================
# MAIN CON MENÚ MEJORADO
# ============================================================================
def main():
    """Función principal con menú mejorado"""
    while True:
        print("\n" + "="*70)
        print("DETECTOR DE PLACAS COLOMBIANAS CON FILTRO DE COLOR AMARILLO")
        print("="*70)
        
        crear_carpetas()
        
        print("\n=== MENU PRINCIPAL ===")
        print("1. Entrenar modelo nuevo")
        print("2. Usar modelo entrenado para detectar placas")
        print("3. Consultar chatbot de placas y pico y placa")
        print("4. Salir")
        
        opcion = input("\nElige una opcion (1/2/3/4): ").strip()
        
        if opcion == "4":
            print("\nGracias por usar el detector de placas!")
            print("Hasta pronto!\n")
            break
        
        elif opcion == "1":
            print("\n--- Modo entrenamiento ---")
            
            X, y = cargar_dataset()
            
            if X is None:
                print("\nNo se puede entrenar sin dataset")
                input("\nPresiona ENTER para volver al menu...")
                continue
            
            modelo = crear_modelo_deteccion()
            historia, modelo = entrenar_modelo(modelo, X, y, epochs=20)
            
            # Guardar modelo
            print("\nGuardando modelo...")
            try:
                modelo.save(MODEL_PATH, save_format='h5')
                print("Modelo guardado correctamente: " + MODEL_PATH)
            except Exception as e:
                print("Error guardando en H5, intentando formato SavedModel...")
                modelo_dir = MODEL_PATH.replace('.h5', '_savedmodel')
                modelo.save(modelo_dir, save_format='tf')
                print("Modelo guardado en formato SavedModel: " + modelo_dir)
            
            input("\nPresiona ENTER para volver al menu...")
        
        elif opcion == "2":
            print("\n--- Modo deteccion ---")
            
            # Cargar modelo
            if not os.path.exists(MODEL_PATH):
                modelo_dir = MODEL_PATH.replace('.h5', '_savedmodel')
                if os.path.exists(modelo_dir):
                    MODEL_PATH_USAR = modelo_dir
                else:
                    print("\nERROR: No existe el modelo entrenado")
                    print("Primero debes entrenar el modelo (opcion 1)")
                    input("\nPresiona ENTER para volver al menu...")
                    continue
            else:
                MODEL_PATH_USAR = MODEL_PATH
            
            print("\nCargando modelo desde: " + MODEL_PATH_USAR)
            try:
                modelo = keras.models.load_model(MODEL_PATH_USAR, compile=False)
                modelo.compile(optimizer='adam', loss='mse', metrics=['mae'])
                print("Modelo cargado correctamente")
            except Exception as e:
                print("ERROR al cargar modelo: " + str(e))
                input("\nPresiona ENTER para volver al menu...")
                continue
            
            # Seleccionar fuente de video
            print("\n=== Selecciona fuente de video ===")
            print("1. Webcam")
            print("2. Archivo de video")
            print("3. Volver al menu principal")
            
            fuente = input("\nElige (1/2/3): ").strip()
            
            if fuente == "3":
                continue
            elif fuente == "1":
                video_source = 0
            elif fuente == "2":
                video_source = input("Ruta completa del video: ").strip()
                video_source = video_source.strip('"').strip("'")
            else:
                print("Opcion invalida")
                input("\nPresiona ENTER para volver al menu...")
                continue
            
            guardar = input("\nGuardar video procesado? (s/n): ").lower() == 's'
            
            # Procesar video
            procesar_video(modelo, video_source, guardar)
            
            # Después de procesar, volver al menú
            input("\nPresiona ENTER para volver al menu principal...")
        
        elif opcion == "3":
            print("\n--- Chatbot de Placas y Pico y Placa ---")
            
            # Importar el chatbot
            try:
                from chatbot_placas import ChatbotPlacas
                
                GROQ_API_KEY = ""
                
                print("\nInicializando chatbot...")
                chatbot = ChatbotPlacas(GROQ_API_KEY)
                print("✓ Chatbot listo")
                
                # Menú del chatbot
                while True:
                    print("\n" + "="*70)
                    print("CHATBOT DE PLACAS Y PICO Y PLACA")
                    print("="*70)
                    print("\nOpciones:")
                    print("1. Ver placas detectadas")
                    print("2. Ver placas en infracción")
                    print("3. Ver horarios de pico y placa")
                    print("4. Hacer pregunta personalizada")
                    print("5. Recargar datos")
                    print("6. Limpiar archivos (eliminar placas con caracteres especiales)")
                    print("7. Volver al menú principal")
                    
                    opcion_chatbot = input("\nElige una opcion (1-7): ").strip()
                    
                    if opcion_chatbot == "7":
                        break
                    
                    elif opcion_chatbot == "1":
                        print("\n" + "="*70)
                        print("PLACAS DETECTADAS (VÁLIDAS)")
                        print("="*70)
                        from chatbot_placas import mostrar_tabla_placas
                        tabla = mostrar_tabla_placas(chatbot.detecciones)
                        print(tabla)
                    
                    elif opcion_chatbot == "2":
                        print("\n" + "="*70)
                        print("ANÁLISIS DE PICO Y PLACA - TODAS LAS PLACAS")
                        print("="*70)
                        from chatbot_placas import mostrar_tabla_infracciones
                        tabla = mostrar_tabla_infracciones(chatbot.analisis_pico_y_placa, chatbot.detecciones)
                        print(tabla)
                    
                    elif opcion_chatbot == "3":
                        print("\n" + "="*70)
                        print("HORARIOS DE PICO Y PLACA")
                        print("="*70)
                        print("\nHorario de Pico y Placa en Colombia:")
                        print("  • 07:00 AM - 07:00 PM (horario continuo)")
                        print("\nDías de restricción por último dígito de la placa:")
                        print("  • Lunes: placas terminadas en 0 y 1")
                        print("  • Martes: placas terminadas en 2 y 3")
                        print("  • Miércoles: placas terminadas en 4 y 5")
                        print("  • Jueves: placas terminadas en 6 y 7")
                        print("  • Viernes: placas terminadas en 8 y 9")
                        print("  • Sábados y domingos: NO hay restricción")
                    
                    elif opcion_chatbot == "4":
                        pregunta = input("\nEscribe tu pregunta sobre placas o pico y placa: ").strip()
                        if pregunta:
                            print("\n" + "="*70)
                            print("RESPUESTA DEL CHATBOT")
                            print("="*70)
                            respuesta = chatbot.consultar(pregunta)
                            print(respuesta)
                        else:
                            print("Por favor, escribe una pregunta válida.")
                    
                    elif opcion_chatbot == "5":
                        print("\nRecargando datos...")
                        chatbot.cargar_datos(silencioso=False)  # Mostrar mensajes al recargar
                        print("✓ Datos recargados correctamente")
                    
                    elif opcion_chatbot == "6":
                        print("\n" + "="*70)
                        print("LIMPIAR ARCHIVOS JSON")
                        print("="*70)
                        confirmar = input("\n¿Estás seguro de limpiar los archivos JSON eliminando placas con caracteres especiales? (s/n): ").strip().lower()
                        if confirmar == 's':
                            from chatbot_placas import limpiar_archivos_json
                            limpiar_archivos_json()
                            print("\nRecargando datos después de la limpieza...")
                            chatbot.cargar_datos(silencioso=False)
                        else:
                            print("Operación cancelada.")
                    
                    else:
                        print("Opción inválida. Por favor, elige una opción del 1 al 7.")
                    
                    input("\nPresiona ENTER para continuar...")
            
            except ImportError as e:
                print("\nERROR: No se pudo importar el chatbot")
                print("Asegúrate de que el archivo 'chatbot_placas.py' esté en el mismo directorio")
                print("Error: " + str(e))
                input("\nPresiona ENTER para volver al menu...")
            except Exception as e:
                print("\nERROR al inicializar chatbot: " + str(e))
                print("Verifica que la API key de Groq sea correcta y que tengas conexión a internet")
                input("\nPresiona ENTER para volver al menu...")
        
        else:
            print("Opcion invalida")
            input("\nPresiona ENTER para volver al menu...")

if __name__ == "__main__":
    main()