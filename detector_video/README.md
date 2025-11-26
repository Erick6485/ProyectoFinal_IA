Sistema de Detección de Placas Vehiculares y Clasificación de Pico y Placa

Descripción General
Sistema automatizado para la detección y reconocimiento de placas vehiculares colombianas de color amarillo en tiempo real. Combina técnicas de visión por computador, aprendizaje profundo y OCR para identificar, validar y leer placas vehiculares desde video en vivo o archivos pregrabados.

Características Principales

- Detección inteligente mediante filtrado por color HSV
- Validación con CNN entrenada específicamente para placas colombianas
- OCR optimizado con EasyOCR para máxima precisión
- Procesamiento en tiempo real desde webcam o archivos de video
- Registro automático en formatos CSV y JSON
- Prevención de duplicados mediante algoritmo IoU
- Integración con chatbot para análisis de pico y placa


1. Arquitectura del Sistema
El sistema opera en tres etapas secuenciales:
┌─────────────────────────────────────────────────────────────┐
│  1. DETECCIÓN POR COLOR (HSV)                               │
│     • Identifica regiones amarillas candidatas              │
│     • Filtrado morfológico y por geometría                  │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  2. VALIDACIÓN CON CNN                                      │
│     • Red neuronal convolucional                            │
│     • Clasifica candidatos como placa/no-placa             │
│     • Predice coordenadas precisas del bounding box        │
└─────────────────────┬───────────────────────────────────────┘
                      │
                      ▼
┌─────────────────────────────────────────────────────────────┐
│  3. RECONOCIMIENTO OCR                                      │
│     • Preprocesamiento adaptativo (CLAHE, bilateral)       │
│     • Extracción de texto con EasyOCR                      │
│     • Validación de formato colombiano (ABC 123)           │
└─────────────────────────────────────────────────────────────┘

2. Tecnologías Utilizadas
ComponenteTecnologíaVersión RecomendadaDeep LearningTensorFlow/Keras2.xVisión por ComputadorOpenCV4.xOCREasyOCR1.6+Procesamiento NuméricoNumPy1.21+Manejo de DatosPandas1.3+Machine LearningScikit-learn1.0+

3. Instalación
Requisitos Previos

Python 3.8 o superior
(Opcional) CUDA para aceleración GPU

Instalación de Dependencias
bash# Clonar el repositorio
git clone https://github.com/tu-usuario/deteccion-placas.git
cd deteccion-placas

# Crear entorno virtual (recomendado)
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate

# Instalar dependencias
pip install tensorflow opencv-python opencv-contrib-python
pip install numpy pandas scikit-learn
pip install easyocr
pip install matplotlib seaborn
Estructura de Directorios
El sistema creará automáticamente la siguiente estructura:
proyecto/
├── dataset_placas/
│   ├── imagenes/              # Imágenes de entrenamiento
│   └── anotaciones/           # Archivos CSV o TXT con coordenadas
├── modelos/
│   └── modelo_placas.h5       # Modelo CNN entrenado
└── resultados/
    ├── placas/                # Imágenes recortadas de placas detectadas
    ├── videos_procesados/     # Videos con anotaciones
    └── registros/             # Archivos CSV y JSON de detecciones

4. Uso del Sistema
4.1. Preparar el Dataset de Entrenamiento
Coloca tus imágenes en dataset_placas/imagenes/ y las anotaciones en uno de estos formatos:
Opción A: Archivo CSV consolidado (dataset_placas/anotaciones/anotaciones.csv)
csvfilename,xmin,ymin,xmax,ymax
imagen1.jpg,100,50,300,150
imagen2.jpg,120,60,320,160
Opción B: Archivos TXT individuales (uno por imagen)
# imagen1.txt
0.5 0.4 0.3 0.15 1
# x_centro y_centro ancho alto tiene_placa (valores normalizados 0-1)
4.2. Entrenar el Modelo
pythonfrom sistema_placas import crear_modelo_deteccion, entrenar_modelo, cargar_dataset

# Cargar datos
X, y = cargar_dataset()

# Crear y entrenar modelo
modelo = crear_modelo_deteccion()
historia = entrenar_modelo(modelo, X, y, epochs=50)

# Guardar modelo
modelo.save('modelos/modelo_placas.h5')
4.3. Procesar Video
Desde Webcam
pythonfrom sistema_placas import procesar_video
from tensorflow.keras.models import load_model

# Cargar modelo entrenado
modelo = load_model('modelos/modelo_placas.h5')

# Procesar desde webcam (fuente 0)
procesar_video(modelo, video_source=0, guardar_video=False)
Desde Archivo de Video
python# Procesar video pregrabado y guardar resultado
procesar_video(
    modelo, 
    video_source='videos/trafico.mp4',
    guardar_video=True
)
4.4. Controles Durante la Ejecución
TeclaAcciónQFinalizar procesamientoSGuardar captura manual del frame actualESCSalir del programa

5. Resultados y Salidas
Archivos Generados
CSV de Detecciones (registros/detecciones_YYYYMMDD_HHMMSS.csv)
csvnumero,fecha,hora,placa,confianza_ocr,confianza_deteccion,x,y,w,h,imagen_path
1,2025-11-25,14:30:15,ABC 123,95.5,98.2,0.45,0.52,0.18,0.09,placas/placa_001.jpg
2,2025-11-25,14:31:22,XYZ 789,92.8,97.1,0.51,0.48,0.17,0.08,placas/placa_002.jpg
JSON de Detecciones (registros/detecciones_YYYYMMDD_HHMMSS.json)
json{
  "metadata": {
    "fecha_procesamiento": "2025-11-25",
    "total_detecciones": 45,
    "frames_procesados": 1200,
    "origen_video": "webcam_0"
  },
  "detecciones": [
    {
      "numero": 1,
      "timestamp": "2025-11-25 14:30:15",
      "placa": "ABC 123",
      "confianza_ocr": 95.5,
      "confianza_deteccion": 98.2,
      "bbox": {"x": 0.45, "y": 0.52, "w": 0.18, "h": 0.09},
      "imagen_path": "placas/placa_001.jpg",
      "lecturas_ocr": [
        {"texto": "ABC", "confianza": 96.2},
        {"texto": "123", "confianza": 94.8}
      ]
    }
  ]
}

6. Configuración Avanzada
Parámetros Globales
Edita estas constantes en el código principal:
python# Tamaño de imagen para CNN
IMG_SIZE = (128, 128)

# Umbrales de confianza
CONFIDENCE_THRESHOLD = 0.7      # Confianza mínima CNN
OCR_CONFIDENCE_THRESHOLD = 0.6  # Confianza mínima OCR

# Detección de duplicados
IOU_THRESHOLD = 0.5             # Umbral de IoU para duplicados
HISTORY_SIZE = 30               # Tamaño del historial de detecciones

# Frecuencia de procesamiento
DETECTION_INTERVAL = 5          # Frames entre detecciones CNN
OCR_INTERVAL = 15               # Frames entre ejecuciones OCR
Rangos de Color HSV para Amarillo
python# Ajusta según condiciones de iluminación de tu entorno
YELLOW_RANGES = [
    # Rango 1: Amarillo estándar
    ([20, 100, 100], [30, 255, 255]),
    
    # Rango 2: Amarillo-verdoso (sombra)
    ([25, 50, 50], [35, 255, 255]),
    
    # Rango 3: Amarillo claro (alta iluminación)
    ([15, 80, 150], [35, 255, 255])
]

7. Casos de Uso
1. Monitoreo de Pico y Placa
pythonimport pandas as pd
from datetime import datetime

# Cargar detecciones
df = pd.read_csv('resultados/registros/detecciones_20251125.csv')

# Filtrar por último dígito (ejemplo: pico y placa para dígitos 5 y 6)
restriccion = df[df['placa'].str[-1].isin(['5', '6'])]

print(f"Vehículos con restricción detectados: {len(restriccion)}")
2. Estadísticas de Tráfico
python# Análisis de horas pico
df['hora'] = pd.to_datetime(df['hora']).dt.hour
trafico_por_hora = df.groupby('hora').size()

print("Distribución de tráfico por hora:")
print(trafico_por_hora)
3. Integración con Chatbot
pythonimport json

# Cargar datos para chatbot
with open('resultados/registros/detecciones_20251125.json', 'r') as f:
    datos = json.load(f)

def consultar_placa(numero_placa):
    """Función para chatbot que consulta si una placa fue detectada"""
    for deteccion in datos['detecciones']:
        if deteccion['placa'] == numero_placa:
            return {
                'encontrada': True,
                'timestamp': deteccion['timestamp'],
                'confianza': deteccion['confianza_deteccion']
            }
    return {'encontrada': False}

8. Solución de Problemas
Problema: Baja tasa de detección
Soluciones:

Ajusta los rangos de color HSV según tu iluminación
Reduce CONFIDENCE_THRESHOLD (pero aumentarán falsos positivos)
Mejora la calidad de la cámara o iluminación del ambiente
Entrena el modelo con más datos de tu entorno específico

Problema: Muchos falsos positivos
Soluciones:

Aumenta CONFIDENCE_THRESHOLD
Ajusta los filtros de área y relación de aspecto en detectar_region_amarilla()
Amplía el dataset de entrenamiento con ejemplos negativos

Problema: OCR incorrecto
Soluciones:

Verifica que las placas estén relativamente cerca y enfocadas
Ajusta parámetros de preprocesamiento (CLAHE, bilateral)
Aumenta OCR_CONFIDENCE_THRESHOLD para filtrar lecturas dudosas
Considera entrenar un modelo OCR personalizado

Problema: Alto consumo de recursos
Soluciones:

Aumenta DETECTION_INTERVAL y OCR_INTERVAL
Reduce la resolución del video de entrada
Procesa video pregrabado en lugar de tiempo real
Habilita aceleración GPU si está disponible


9. Mejoras Futuras

 Soporte para placas de múltiples colores (blancas, verdes)
 Implementación de tracking de vehículos entre frames
 Modelo YOLO para detección más rápida
 Validación contra base de datos de placas registradas
 Detección de placas en múltiples países
 API REST para integración con otros sistemas
 Dashboard web en tiempo real
 Detección nocturna con iluminación infrarroja


10. Autores
Javier Andrés Mariaca Novoa
Fundación Universitaria de Popayán
Facultad de Ingeniería - Inteligencia Artificial
Docente: Mag. Ing. Carlos Ordoñez

Licencia
Este proyecto se desarrolló con fines académicos en el marco del curso de Inteligencia Artificial.

Contribuciones
Las contribuciones son bienvenidas. Por favor:

Haz fork del repositorio
Crea una rama para tu feature (git checkout -b feature/AmazingFeature)
Commit tus cambios (git commit -m 'Add some AmazingFeature')
Push a la rama (git push origin feature/AmazingFeature)
Abre un Pull Request


====================================================================================================================



# Chatbot de Placas - Pico y Placa Colombia

Chatbot inteligente que utiliza Groq API para consultar información sobre placas vehiculares detectadas y proporcionar información sobre pico y placa en Colombia.

## Características

-  Consulta placas detectadas con fecha y hora
-  Información sobre días de pico y placa en Colombia
-  Análisis de placas en infracción de pico y placa
-  Horarios de pico y placa
-  Consultas personalizadas usando IA (Groq API)

## Instalación

1. Instalar la librería de Groq:
```bash
pip install groq
```

O usar el archivo de requisitos:
```bash
pip install -r requirements_chatbot.txt
```

## Configuración

El chatbot está configurado para usar la API key de Groq. Si necesitas cambiarla, edita el archivo `chatbot_placas.py` y modifica la variable `GROQ_API_KEY`.

## Uso

Ejecutar el chatbot:
```bash
python chatbot_placas.py
```

### Opciones del Menú

1. **Consultar placas detectadas**: Muestra todas las placas detectadas con fecha y hora
2. **Ver días de pico y placa**: Muestra los días de restricción según el último dígito de la placa
3. **Ver placas en infracción**: Analiza qué placas están circulando en días/horarios prohibidos
4. **Ver horarios de pico y placa**: Muestra los horarios de restricción
5. **Hacer pregunta personalizada**: Permite hacer cualquier pregunta al chatbot usando IA
6. **Recargar datos**: Recarga los archivos JSON de detecciones
7. **Salir**: Cierra el chatbot

## Pico y Placa en Colombia

### Horarios
- **Mañana**: 06:00 - 08:30
- **Tarde**: 15:00 - 19:30

### Días de Restricción
- **Lunes**: Placas terminadas en 0 y 1
- **Martes**: Placas terminadas en 2 y 3
- **Miércoles**: Placas terminadas en 4 y 5
- **Jueves**: Placas terminadas en 6 y 7
- **Viernes**: Placas terminadas en 8 y 9
- **Sábados y Domingos**: NO hay restricción

## Estructura de Archivos

El chatbot lee automáticamente todos los archivos JSON generados por el detector de placas en:
```
resultados/registros/detecciones_*.json
```

## Notas

- El chatbot utiliza el modelo `llama-3.1-70b-versatile` de Groq
- Las respuestas están optimizadas para español
- El análisis de pico y placa se realiza automáticamente al cargar los datos

## Requisitos

- Python 3.7+
- groq (instalar con pip)
- Archivos JSON de detecciones generados por el detector de placas

