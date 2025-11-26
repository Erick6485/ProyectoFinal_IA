# ============================================================================
# LIBRERÍAS
# ============================================================================
import os
import json
import glob
import re
from datetime import datetime
from typing import Dict, List, Optional
from groq import Groq

# Intentar importar pandas para tablas, si no está disponible usar formato simple
try:
    import pandas as pd
    PANDAS_DISPONIBLE = True
except ImportError:
    PANDAS_DISPONIBLE = False

# ============================================================================
# CONFIGURACIÓN GLOBAL
# ============================================================================
RESULTS_DIR = 'resultados'
REGISTROS_DIR = RESULTS_DIR + '/registros'
GROQ_API_KEY = ""

# Horarios de Pico y Placa en Colombia (7:00 AM - 7:00 PM)
PICO_Y_PLACA_HORARIOS = {
    'inicio': '07:00',
    'fin': '19:00'
}

# Umbral mínimo de confianza para considerar una placa como válida (solo para mostrar, no para eliminar)
# Se usa solo para agrupar y seleccionar la mejor entre placas idénticas
UMBRAL_CONFIANZA = 0  # Sin umbral mínimo - mostrar todas las placas válidas

# Días de Pico y Placa en Colombia (último dígito de la placa)
# Basado en el sistema de Bogotá
PICO_Y_PLACA_DIAS = {
    0: ['lunes'],  # Lunes: 0, 1
    1: ['lunes'],
    2: ['martes'],  # Martes: 2, 3
    3: ['martes'],
    4: ['miercoles'],  # Miércoles: 4, 5
    5: ['miercoles'],
    6: ['jueves'],  # Jueves: 6, 7
    7: ['jueves'],
    8: ['viernes'],  # Viernes: 8, 9
    9: ['viernes']
}

print("Librerias cargadas")

# ============================================================================
# FUNCIONES DE UTILIDAD
# ============================================================================
def limpiar_archivos_json():
    """Limpia los archivos JSON eliminando placas con caracteres especiales"""
    if not os.path.exists(REGISTROS_DIR):
        print(f"INFO: No existe la carpeta {REGISTROS_DIR}")
        return
    
    archivos_json = glob.glob(os.path.join(REGISTROS_DIR, 'detecciones_*.json'))
    
    if not archivos_json:
        print("No se encontraron archivos JSON para limpiar")
        return
    
    total_eliminadas = 0
    total_mantenidas = 0
    
    for archivo_json in archivos_json:
        try:
            with open(archivo_json, 'r', encoding='utf-8') as f:
                datos = json.load(f)
            
            detecciones_originales = []
            if 'detecciones' in datos:
                detecciones_originales = datos['detecciones']
            elif isinstance(datos, list):
                detecciones_originales = datos
                datos = {'detecciones': datos}
            
            # Filtrar placas válidas
            detecciones_limpias = []
            for det in detecciones_originales:
                texto_placa = det.get('texto_placa', '').strip()
                if es_placa_valida(texto_placa):
                    detecciones_limpias.append(det)
                    total_mantenidas += 1
                else:
                    total_eliminadas += 1
            
            # Actualizar datos
            if 'detecciones' in datos:
                datos['detecciones'] = detecciones_limpias
                if 'metadata' in datos:
                    datos['metadata']['total_detecciones'] = len(detecciones_limpias)
            
            # Guardar archivo limpio
            with open(archivo_json, 'w', encoding='utf-8') as f:
                json.dump(datos, f, indent=2, ensure_ascii=False)
            
        except Exception as e:
            print(f"Error limpiando {os.path.basename(archivo_json)}: {e}")
    
    print(f"\nLimpieza completada:")
    print(f"  • Placas eliminadas: {total_eliminadas}")
    print(f"  • Placas mantenidas: {total_mantenidas}")

def cargar_todas_las_detecciones(silencioso=False):
    """Carga todas las detecciones de todos los archivos JSON"""
    todas_detecciones = []
    
    if not os.path.exists(REGISTROS_DIR):
        if not silencioso:
            print(f"INFO: No existe la carpeta {REGISTROS_DIR}")
            print(f"Se creará automáticamente cuando se detecten placas")
        return []
    
    # Buscar todos los archivos JSON (ordenados por fecha, más recientes primero)
    archivos_json = sorted(glob.glob(os.path.join(REGISTROS_DIR, 'detecciones_*.json')), reverse=True)
    
    if not archivos_json:
        if not silencioso:
            print(f"INFO: No se encontraron archivos JSON en {REGISTROS_DIR}")
        return []
    
    if not silencioso:
        print(f"Encontrados {len(archivos_json)} archivo(s) JSON")
    
    for archivo_json in archivos_json:
        try:
            with open(archivo_json, 'r', encoding='utf-8') as f:
                datos = json.load(f)
                
                # Manejar diferentes formatos de JSON
                if 'detecciones' in datos:
                    # Formato nuevo con metadata
                    detecciones_archivo = datos['detecciones']
                elif isinstance(datos, list):
                    # Formato simple (lista directa)
                    detecciones_archivo = datos
                else:
                    continue
                
                # Agregar nombre del archivo y metadata a cada detección
                for det in detecciones_archivo:
                    if isinstance(det, dict):
                        det['archivo_origen'] = os.path.basename(archivo_json)
                        # Asegurar que tenga los campos necesarios
                        if 'fecha' not in det:
                            det['fecha'] = 'Desconocida'
                        if 'hora' not in det:
                            det['hora'] = 'Desconocida'
                        if 'texto_placa' not in det:
                            det['texto_placa'] = 'Desconocida'
                
                todas_detecciones.extend(detecciones_archivo)
                if not silencioso:
                    print(f" {os.path.basename(archivo_json)}: {len(detecciones_archivo)} detecciones")
                
        except json.JSONDecodeError as e:
            if not silencioso:
                print(f" Error de formato JSON en {os.path.basename(archivo_json)}: {e}")
        except Exception as e:
            if not silencioso:
                print(f" Error cargando {os.path.basename(archivo_json)}: {e}")
    
    if not silencioso:
        print(f"\nTotal de detecciones cargadas: {len(todas_detecciones)}")
    return todas_detecciones

def obtener_ultimo_digito_placa(texto_placa: str) -> Optional[int]:
    """Extrae el último dígito numérico de la placa"""
    # Buscar el último dígito numérico en la placa
    for char in reversed(texto_placa):
        if char.isdigit():
            return int(char)
    return None

def obtener_dia_semana(fecha_str: str) -> str:
    """Obtiene el día de la semana en español"""
    dias = {
        0: 'lunes',
        1: 'martes',
        2: 'miercoles',
        3: 'jueves',
        4: 'viernes',
        5: 'sabado',
        6: 'domingo'
    }
    
    try:
        fecha = datetime.strptime(fecha_str, "%Y-%m-%d")
        return dias[fecha.weekday()]
    except:
        return "desconocido"

def esta_en_horario_pico_y_placa(hora_str: str) -> bool:
    """Verifica si una hora está en horario de pico y placa (7:00 AM - 7:00 PM)"""
    try:
        hora_actual = datetime.strptime(hora_str, "%H:%M:%S").time()
        
        # Horario único: 7:00 AM - 7:00 PM
        inicio = datetime.strptime(PICO_Y_PLACA_HORARIOS['inicio'], "%H:%M").time()
        fin = datetime.strptime(PICO_Y_PLACA_HORARIOS['fin'], "%H:%M").time()
        
        # Verificar si está en el horario
        return inicio <= hora_actual <= fin
    except:
        return False

def es_placa_valida(texto_placa: str) -> bool:
    """Verifica si una placa tiene exactamente 7 caracteres (letras, números o espacios)"""
    if not texto_placa or texto_placa.strip() == '':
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

def filtrar_placas_validas(detecciones: List[Dict]) -> List[Dict]:
    """Filtra solo las placas con caracteres válidos (sin filtrar por confianza)"""
    placas_validas = []
    for det in detecciones:
        texto_placa = det.get('texto_placa', '').strip()
        
        # Filtrar solo por caracteres válidos, no por confianza
        # Esto permite mostrar todas las placas diferentes, incluso con baja confianza
        if (texto_placa and 
            texto_placa != 'Desconocida' and
            es_placa_valida(texto_placa)):
            placas_validas.append(det)
    
    return placas_validas

def seleccionar_mejor_placa_por_grupo(detecciones: List[Dict]) -> List[Dict]:
    """Selecciona la mejor placa (mayor confianza) entre placas idénticas"""
    # Agrupar por texto de placa
    grupos_placas = {}
    for det in detecciones:
        texto_placa = det.get('texto_placa', '').strip()
        if texto_placa:
            if texto_placa not in grupos_placas:
                grupos_placas[texto_placa] = []
            grupos_placas[texto_placa].append(det)
    
    # Para cada grupo, seleccionar la placa con mayor confianza
    mejores_placas = []
    for texto_placa, grupo in grupos_placas.items():
        # Ordenar por confianza descendente y tomar la mejor
        grupo_ordenado = sorted(grupo, key=lambda x: x.get('confianza_porcentaje', 0), reverse=True)
        mejores_placas.append(grupo_ordenado[0])
    
    return mejores_placas

def analizar_placas_pico_y_placa(detecciones: List[Dict]) -> Dict:
    """Analiza qué placas están circulando en días/horarios de pico y placa"""
    placas_infraccion = []
    placas_permitidas = []
    
    for det in detecciones:
        texto_placa = det.get('texto_placa', '')
        fecha = det.get('fecha', '')
        hora = det.get('hora', '')
        
        if not texto_placa or not fecha or not hora:
            continue
        
        ultimo_digito = obtener_ultimo_digito_placa(texto_placa)
        if ultimo_digito is None:
            continue
        
        dia_semana = obtener_dia_semana(fecha)
        dias_prohibidos = PICO_Y_PLACA_DIAS.get(ultimo_digito, [])
        esta_en_horario = esta_en_horario_pico_y_placa(hora)
        
        if dia_semana in dias_prohibidos and esta_en_horario:
            placas_infraccion.append({
                'placa': texto_placa,
                'ultimo_digito': ultimo_digito,
                'fecha': fecha,
                'hora': hora,
                'dia_semana': dia_semana,
                'dias_prohibidos': dias_prohibidos
            })
        else:
            placas_permitidas.append({
                'placa': texto_placa,
                'ultimo_digito': ultimo_digito,
                'fecha': fecha,
                'hora': hora,
                'dia_semana': dia_semana
            })
    
    return {
        'placas_infraccion': placas_infraccion,
        'placas_permitidas': placas_permitidas,
        'total_infracciones': len(placas_infraccion),
        'total_permitidas': len(placas_permitidas)
    }

def generar_resumen_placas(detecciones: List[Dict]) -> str:
    """Genera un resumen de las placas detectadas"""
    if not detecciones:
        return "No hay placas detectadas aún."
    
    total = len(detecciones)
    
    # Agrupar por fecha
    por_fecha = {}
    for det in detecciones:
        fecha = det.get('fecha', 'Desconocida')
        if fecha not in por_fecha:
            por_fecha[fecha] = []
        por_fecha[fecha].append(det)
    
    resumen = f"Total de placas detectadas: {total}\n\n"
    resumen += "Placas por fecha:\n"
    
    for fecha in sorted(por_fecha.keys()):
        placas_dia = por_fecha[fecha]
        resumen += f"\n{fecha} ({len(placas_dia)} placas):\n"
        
        for det in placas_dia[:10]:  # Máximo 10 por fecha
            placa = det.get('texto_placa', 'Desconocida')
            hora = det.get('hora', 'Desconocida')
            confianza = det.get('confianza_porcentaje', 0)
            resumen += f"{placa} - {hora} (confianza: {confianza}%)\n"
        
        if len(placas_dia) > 10:
            resumen += f"  ... y {len(placas_dia) - 10} más\n"
    
    return resumen

# ============================================================================
# FUNCIONES PARA MOSTRAR TABLAS
# ============================================================================
def mostrar_tabla_placas(detecciones: List[Dict]) -> str:
    """Muestra las placas detectadas en formato de tabla"""
    if not detecciones:
        return "No hay placas detectadas válidas."
    
    # Filtrar solo placas con caracteres válidos (ya vienen filtradas, pero por si acaso)
    placas_validas = filtrar_placas_validas(detecciones)
    
    if not placas_validas:
        return "No hay placas con caracteres válidos (solo letras, números y espacios)."
    
    if PANDAS_DISPONIBLE:
        # Usar pandas para tabla más bonita
        datos = []
        for det in placas_validas:
            texto_placa = det.get('texto_placa', 'N/A')
            # Limitar a 7 caracteres (6 letras/números + 1 espacio)
            placa_limpiada = texto_placa[:7] if texto_placa != 'N/A' else 'N/A'
            datos.append({
                'Número': det.get('numero', 'N/A'),
                'Fecha': det.get('fecha', 'N/A'),
                'Hora': det.get('hora', 'N/A'),
                'Placa': placa_limpiada,
                'Confianza (%)': det.get('confianza_porcentaje', 0),
                'Día Semana': obtener_dia_semana(det.get('fecha', ''))
            })
        
        df = pd.DataFrame(datos)
        return "\n" + df.to_string(index=False) + f"\n\nTotal: {len(placas_validas)} placas válidas"
    else:
        # Formato simple sin pandas
        resultado = "\n" + "="*100 + "\n"
        resultado += f"{'Número':<8} {'Fecha':<12} {'Hora':<10} {'Placa':<7} {'Confianza':<12} {'Día':<12}\n"
        resultado += "="*100 + "\n"
        
        for det in placas_validas:
            num = str(det.get('numero', 'N/A'))
            fecha = det.get('fecha', 'N/A')
            hora = det.get('hora', 'N/A')
            texto_placa = det.get('texto_placa', 'N/A')
            # Limitar a 7 caracteres (6 letras/números + 1 espacio)
            placa = texto_placa[:7] if texto_placa != 'N/A' else 'N/A'
            conf = f"{det.get('confianza_porcentaje', 0)}%"
            dia = obtener_dia_semana(fecha)
            
            resultado += f"{num:<8} {fecha:<12} {hora:<10} {placa:<7} {conf:<12} {dia:<12}\n"
        
        resultado += "="*100 + "\n"
        resultado += f"Total: {len(placas_validas)} placas válidas (confianza >= {UMBRAL_CONFIANZA}%)"
        return resultado

def obtener_digitos_pico_y_placa_dia(dia_semana: str) -> str:
    """Obtiene los dígitos de pico y placa para un día de la semana"""
    # Mapeo inverso: día -> dígitos
    dia_digitos = {
        'lunes': '0, 1',
        'martes': '2, 3',
        'miercoles': '4, 5',
        'jueves': '6, 7',
        'viernes': '8, 9',
        'sabado': 'Ninguno',
        'domingo': 'Ninguno'
    }
    return dia_digitos.get(dia_semana.lower(), 'N/A')

def mostrar_tabla_infracciones(analisis: Dict, detecciones: List[Dict]) -> str:
    """Muestra todas las placas con su estado de infracción en formato de tabla"""
    placas_infraccion = analisis.get('placas_infraccion', [])
    placas_permitidas = analisis.get('placas_permitidas', [])
    
    if not placas_infraccion and not placas_permitidas:
        return "No hay placas detectadas para analizar."
    
    # Combinar todas las placas con su estado
    todas_placas = []
    
    # Agregar placas con infracción
    for inf in placas_infraccion:
        dia_semana = inf.get('dia_semana', 'desconocido')
        digitos_dia = obtener_digitos_pico_y_placa_dia(dia_semana)
        todas_placas.append({
            'placa': inf.get('placa', 'N/A'),
            'fecha': inf.get('fecha', 'N/A'),
            'hora': inf.get('hora', 'N/A'),
            'infraccion': 'SÍ',
            'digitos_dia': digitos_dia
        })
    
    # Agregar placas sin infracción
    for perm in placas_permitidas:
        dia_semana = perm.get('dia_semana', 'desconocido')
        digitos_dia = obtener_digitos_pico_y_placa_dia(dia_semana)
        todas_placas.append({
            'placa': perm.get('placa', 'N/A'),
            'fecha': perm.get('fecha', 'N/A'),
            'hora': perm.get('hora', 'N/A'),
            'infraccion': 'NO',
            'digitos_dia': digitos_dia
        })
    
    # Ordenar por fecha y hora (más recientes primero)
    todas_placas.sort(key=lambda x: (x['fecha'], x['hora']), reverse=True)
    
    if PANDAS_DISPONIBLE:
        # Usar pandas para tabla más bonita
        datos = []
        for placa_info in todas_placas:
            texto_placa = placa_info['placa']
            # Limitar a 7 caracteres (6 letras/números + 1 espacio)
            placa_limpiada = texto_placa[:7] if texto_placa != 'N/A' else 'N/A'
            # Solo mostrar SÍ o NO, sin los dígitos
            estado = placa_info['infraccion']
            datos.append({
                'Placa': placa_limpiada,
                'Fecha': placa_info['fecha'],
                'Hora': placa_info['hora'],
                'Infracción': estado
            })
        
        df = pd.DataFrame(datos)
        resultado = "\n" + df.to_string(index=False)
        resultado += f"\n\nResumen:"
        resultado += f"\n  • Infracciones: {len(placas_infraccion)}"
        resultado += f"\n  • Sin infracción: {len(placas_permitidas)}"
        resultado += f"\n  • Total: {len(todas_placas)}"
        return resultado
    else:
        # Formato simple sin pandas
        resultado = "\n" + "="*70 + "\n"
        resultado += f"{'Placa':<7} {'Fecha':<12} {'Hora':<10} {'Infracción':<12}\n"
        resultado += "="*70 + "\n"
        
        for placa_info in todas_placas:
            texto_placa = placa_info['placa']
            # Limitar a 7 caracteres (6 letras/números + 1 espacio)
            placa = texto_placa[:7] if texto_placa != 'N/A' else 'N/A'
            fecha = placa_info['fecha']
            hora = placa_info['hora']
            # Solo mostrar SÍ o NO, sin los dígitos
            estado = placa_info['infraccion']
            
            resultado += f"{placa:<7} {fecha:<12} {hora:<10} {estado:<12}\n"
        
        resultado += "="*70 + "\n"
        resultado += f"Resumen:\n"
        resultado += f"  • Infracciones: {len(placas_infraccion)}\n"
        resultado += f"  • Sin infracción: {len(placas_permitidas)}\n"
        resultado += f"  • Total: {len(todas_placas)}"
        return resultado

# ============================================================================
# CHATBOT CON GROQ API
# ============================================================================
class ChatbotPlacas:
    def __init__(self, api_key: str):
        """Inicializa el chatbot con Groq API"""
        self.client = Groq(api_key=api_key)
        self.detecciones = []
        self.analisis_pico_y_placa = {}
        self.cargar_datos(silencioso=True)  # Cargar datos sin mostrar mensajes al iniciar
    
    def cargar_datos(self, silencioso=False):
        """Carga las detecciones y realiza análisis (solo placas con caracteres válidos)"""
        if not silencioso:
            print("\n" + "="*70)
            print("CARGANDO DETECCIONES DESDE ARCHIVOS JSON")
            print("="*70)
        todas_detecciones = cargar_todas_las_detecciones(silencioso=silencioso)
        
        # Filtrar solo placas con caracteres válidos (sin filtrar por confianza)
        # Esto permite mostrar todas las placas diferentes, incluso con baja confianza
        self.detecciones = filtrar_placas_validas(todas_detecciones)
        
        if not silencioso and len(todas_detecciones) > len(self.detecciones):
            descartadas = len(todas_detecciones) - len(self.detecciones)
            print(f"  ⚠ Se descartaron {descartadas} placas con caracteres especiales inválidos")
        
        if self.detecciones:
            if not silencioso:
                print("\nAnalizando pico y placa...")
            self.analisis_pico_y_placa = analizar_placas_pico_y_placa(self.detecciones)
            if not silencioso:
                print(f"Análisis completado:")
                print(f"  - Infracciones detectadas: {self.analisis_pico_y_placa['total_infracciones']}")
                print(f"  - Placas circulando correctamente: {self.analisis_pico_y_placa['total_permitidas']}")
        else:
            if not silencioso:
                print("\n No hay detecciones válidas disponibles aún.")
                print("  (Se requieren placas con solo letras, números y espacios)")
                print("  Ejecuta el detector de placas primero para generar datos.")
            self.analisis_pico_y_placa = {
                'placas_infraccion': [],
                'placas_permitidas': [],
                'total_infracciones': 0,
                'total_permitidas': 0
            }
    
    def obtener_contexto(self) -> str:
        """Genera el contexto para el chatbot"""
        contexto = """Eres un asistente experto en información de tráfico y pico y placa en Colombia.
        
INFORMACIÓN SOBRE PICO Y PLACA EN COLOMBIA:
- Horarios de pico y placa: 
  * 07:00 AM - 07:00 PM (horario continuo)
  
- Días de restricción por último dígito de la placa:
  * Lunes: placas terminadas en 0 y 1
  * Martes: placas terminadas en 2 y 3
  * Miércoles: placas terminadas en 4 y 5
  * Jueves: placas terminadas en 6 y 7
  * Viernes: placas terminadas en 8 y 9
  * Sábados y domingos: NO hay restricción

"""
        
        # Agregar información de detecciones
        contexto += "\n" + "="*70 + "\n"
        contexto += "PLACAS DETECTADAS EN EL PROYECTO:\n"
        contexto += "="*70 + "\n"
        
        if self.detecciones:
            contexto += f"Total de placas detectadas: {len(self.detecciones)}\n\n"
            contexto += generar_resumen_placas(self.detecciones)
            
            # Agregar análisis de pico y placa
            if self.analisis_pico_y_placa:
                contexto += "\n" + "="*70 + "\n"
                contexto += "ANÁLISIS DE PICO Y PLACA:\n"
                contexto += "="*70 + "\n"
                contexto += f"Total de infracciones detectadas: {self.analisis_pico_y_placa['total_infracciones']}\n"
                contexto += f"Total de placas circulando correctamente: {self.analisis_pico_y_placa['total_permitidas']}\n"
                
                if self.analisis_pico_y_placa['placas_infraccion']:
                    contexto += "\n PLACAS EN INFRACCIÓN DE PICO Y PLACA:\n"
                    for inf in self.analisis_pico_y_placa['placas_infraccion'][:15]:
                        contexto += f"  • Placa: {inf['placa']} - Fecha: {inf['fecha']} {inf['hora']} - Día: {inf['dia_semana']}\n"
                        contexto += f"    Último dígito: {inf['ultimo_digito']} (prohibido en: {', '.join(inf['dias_prohibidos'])})\n"
        else:
            contexto += "No hay placas detectadas aún. Los datos se guardan automáticamente en archivos JSON\n"
            contexto += "cuando se ejecuta el detector de placas.\n"
        
        contexto += "\n" + "="*70 + "\n"
        contexto += "Responde de forma clara y concisa en español."
        
        return contexto
    
    def consultar(self, pregunta: str) -> str:
        """Consulta al chatbot con Groq API"""
        # Lista de modelos a intentar (en orden de preferencia)
        modelos = [
            "llama-3.1-8b-instant",      # Modelo rápido y estable
            "llama-3.3-70b-versatile",   # Modelo más reciente si está disponible
            "mixtral-8x7b-32768",        # Alternativa
            "gemma2-9b-it"               # Otra alternativa
        ]
        
        contexto = self.obtener_contexto()
        mensaje_completo = contexto + "\n\nPregunta del usuario: " + pregunta
        
        # Intentar con cada modelo hasta que uno funcione
        ultimo_error = None
        for modelo in modelos:
            try:
                chat_completion = self.client.chat.completions.create(
                    messages=[
                        {
                            "role": "system",
                            "content": "Eres un asistente experto en información de tráfico, placas vehiculares y pico y placa en Colombia. Responde siempre en español de forma clara y concisa."
                        },
                        {
                            "role": "user",
                            "content": mensaje_completo
                        }
                    ],
                    model=modelo,
                    temperature=0.7,
                    max_tokens=1000
                )
                
                respuesta = chat_completion.choices[0].message.content
                return respuesta
            
            except Exception as e:
                ultimo_error = e
                # Si el error es que el modelo no existe, intentar con el siguiente
                if "model" in str(e).lower() or "decommissioned" in str(e).lower():
                    continue
                else:
                    # Si es otro tipo de error, devolverlo
                    return f"Error al consultar: {str(e)}"
        
        # Si ningún modelo funcionó, devolver el último error
        return f"Error al consultar: {str(ultimo_error)}"

# ============================================================================
# MENÚ INTERACTIVO
# ============================================================================
def mostrar_menu():
    """Muestra el menú principal"""
    print("\n" + "="*70)
    print("CHATBOT DE PLACAS - PICO Y PLACA COLOMBIA")
    print("="*70)
    print("\nOpciones disponibles:")
    print("1. Consultar placas detectadas")
    print("2. Ver días de pico y placa")
    print("3. Ver placas en infracción de pico y placa")
    print("4. Ver horarios de pico y placa")
    print("5. Hacer pregunta personalizada al chatbot")
    print("6. Recargar datos")
    print("7. Salir")

def consulta_rapida(chatbot: ChatbotPlacas, opcion: int):
    """Procesa consultas rápidas predefinidas"""
    if opcion == 1:
        print("\n" + "="*70)
        print("PLACAS DETECTADAS")
        print("="*70)
        respuesta = chatbot.consultar("Muestra todas las placas detectadas con su fecha y hora")
        print(respuesta)
    
    elif opcion == 2:
        print("\n" + "="*70)
        print("DÍAS DE PICO Y PLACA")
        print("="*70)
        respuesta = chatbot.consultar("¿Cuáles son los días de pico y placa en Colombia según el último dígito de la placa?")
        print(respuesta)
    
    elif opcion == 3:
        print("\n" + "="*70)
        print("PLACAS EN INFRACCIÓN")
        print("="*70)
        if chatbot.analisis_pico_y_placa['placas_infraccion']:
            respuesta = chatbot.consultar("Muestra las placas que están circulando en días/horarios de pico y placa prohibidos")
            print(respuesta)
        else:
            print("No se detectaron infracciones de pico y placa.")
    
    elif opcion == 4:
        print("\n" + "="*70)
        print("HORARIOS DE PICO Y PLACA")
        print("="*70)
        respuesta = chatbot.consultar("¿Cuáles son los horarios de pico y placa en Colombia?")
        print(respuesta)

def main():
    """Función principal"""
    print("\n" + "="*70)
    print("INICIANDO CHATBOT DE PLACAS")
    print("="*70)
    
    # Inicializar chatbot
    try:
        chatbot = ChatbotPlacas(GROQ_API_KEY)
        print("\n Chatbot inicializado correctamente")
    except Exception as e:
        print(f"\n Error al inicializar chatbot: {e}")
        print("Verifica que la API key de Groq sea correcta")
        return
    
    # Bucle principal
    while True:
        mostrar_menu()
        opcion = input("\nElige una opción (1-7): ").strip()
        
        if opcion == "7":
            print("\n¡Hasta luego!")
            break
        
        elif opcion in ["1", "2", "3", "4"]:
            consulta_rapida(chatbot, int(opcion))
        
        elif opcion == "5":
            pregunta = input("\nEscribe tu pregunta: ").strip()
            if pregunta:
                print("\n" + "="*70)
                print("RESPUESTA DEL CHATBOT")
                print("="*70)
                respuesta = chatbot.consultar(pregunta)
                print(respuesta)
            else:
                print("Por favor, escribe una pregunta válida.")
        
        elif opcion == "6":
            print("\nRecargando datos...")
            chatbot.cargar_datos()
            print(" Datos recargados")
        
        else:
            print("Opción inválida. Por favor, elige una opción del 1 al 7.")
        
        input("\nPresiona ENTER para continuar...")

if __name__ == "__main__":
    main()

