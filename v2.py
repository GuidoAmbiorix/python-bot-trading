# ctrader_auto_bot.py
# Bot cTrader simplificado para la ejecución de operaciones basadas en análisis de imagen.
# El cierre de operaciones es manual.

import pyautogui
import keyboard
import time
import threading
import sys
import pytesseract
import numpy as np
import cv2
from collections import deque
from datetime import datetime, time as dtime
import json
import os

# --- IMPORTANTE: Configura la ruta de Tesseract ---
# Asegúrate de que esta ruta sea correcta para tu sistema.
try:
    pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
except Exception:
    print("[ERROR] No se encontró Tesseract. Asegúrate de que esté instalado y la ruta sea correcta.")

# --- Variables Globales y Parámetros de Estrategia ---
zonas = {
    "zona_vela": None,
    "boton_buy": None,
    "boton_sell": None,
    "boton_confirmar": None,
    "mercados": []
}
bot_activo = False
mercado_actual_index = 0

# Parámetros de la estrategia de cruce de medias
LONGITUD_MEDIA_RAPIDA = 5
LONGITUD_MEDIA_LENTA = 15
LONGITUD_MEDIA_FILTRO = 50 

# Rango de color para detectar el precio en el gráfico (formato HSV)
PRECIO_LOWER = np.array([5, 150, 150])
PRECIO_UPPER = np.array([25, 255, 255])

# Tiempos de espera
TIEMPO_MAX_BUSQUEDA_SEGUNDOS = 120 # 2 minutos
PAUSA_POST_OPERACION_SEGUNDOS = 30 # 30 segundos

# --------------------------- Utilidades ---------------------------
def print_h(msg): print(f"\n{msg}")
def info(msg): print(f"[INFO] {msg}")
def warn(msg): print(f"[WARN] {msg}")
def err(msg): print(f"[ERROR] {msg}")

def countdown(segundos, mensaje=""):
    for i in range(segundos, -1, -1):
        if not bot_activo:
            sys.stdout.write("\n🛑 Conteo interrumpido.\n")
            sys.stdout.flush()
            return False
        sys.stdout.write(f"\r{mensaje}{i:02d}s   ")
        sys.stdout.flush()
        time.sleep(1)
    sys.stdout.write("\n")
    sys.stdout.flush()
    return True

# --------------------------- Calibración de Zonas ---------------------------
def configurar_zonas():
    print_h("----- ⚙️ Configuración de Zonas del Bot -----")
    print("Asegúrate de que la ventana de cTrader esté visible y sin obstrucciones.")

    def capturar_region(nombre, descripcion):
        input(f"\nPresiona ENTER, mueve el ratón a la ESQUINA SUPERIOR IZQUIERDA de '{descripcion}' y espera 2s.")
        time.sleep(2)
        x1, y1 = pyautogui.position()
        input(f"Ahora, mueve el ratón a la ESQUINA INFERIOR DERECHA de '{descripcion}' y espera 2s.")
        time.sleep(2)
        x2, y2 = pyautogui.position()
        zonas[nombre] = (x1, y1, x2 - x1, y2 - y1)
        info(f"Zona '{nombre}' guardada: {zonas[nombre]}")

    def capturar_punto(nombre, descripcion):
        input(f"\nPresiona ENTER, mueve el ratón al CENTRO del '{descripcion}' y espera 2s.")
        time.sleep(2)
        zonas[nombre] = pyautogui.position()
        info(f"Punto '{nombre}' guardado: {zonas[nombre]}")

    def capturar_mercados():
        print("\n--- 📈 Configuración de Mercados ---")
        while True:
            if input("¿Deseas agregar un mercado? (s/n): ").lower() != 's':
                break
            num_mercado = len(zonas['mercados']) + 1
            capturar_punto(f"mercado_{num_mercado}", f"MERCADO #{num_mercado}")
            zonas['mercados'].append(zonas.pop(f"mercado_{num_mercado}"))

    capturar_region("zona_vela", "la zona grande del gráfico de velas")
    capturar_punto("boton_buy", "el botón 'BUY' (comprar)")
    capturar_punto("boton_sell", "el botón 'SELL' (vender)")
    capturar_punto("boton_confirmar", "el botón para confirmar la orden ('Cursar Orden')")
    capturar_mercados()
    info("Configuración de zonas completada.")

# --------------------------- Lógica de Trading y Análisis ---------------------------
def obtener_precio_actual_del_grafico():
    """Captura la zona de velas y detecta la posición vertical del precio por su color."""
    region_velas = zonas.get("zona_vela")
    if not region_velas:
        warn("La zona de velas no está calibrada.")
        return None
    try:
        screenshot = pyautogui.screenshot(region=region_velas)
        imagen = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(imagen, cv2.COLOR_BGR2HSV)
        mascara_precio = cv2.inRange(hsv, PRECIO_LOWER, PRECIO_UPPER)
        puntos_precio = cv2.findNonZero(mascara_precio)
        if puntos_precio is not None:
            # Usamos la mediana para obtener una posición robusta del precio
            return int(np.median(puntos_precio[:, :, 1]))
        return None
    except Exception as e:
        err(f"Error al obtener el precio del gráfico: {e}")
        return None

def analizar_mercado(historial_precios, estado_cruce_previo):
    """Analiza el historial de precios para detectar un cruce de medias con filtro de tendencia."""
    if len(historial_precios) < LONGITUD_MEDIA_FILTRO:
        return "NINGUNA", 0

    precios = list(historial_precios)
    media_rapida = sum(precios[-LONGITUD_MEDIA_RAPIDA:]) / LONGITUD_MEDIA_RAPIDA
    media_lenta = sum(precios[-LONGITUD_MEDIA_LENTA:]) / LONGITUD_MEDIA_LENTA
    media_filtro = sum(precios) / LONGITUD_MEDIA_FILTRO

    # El estado actual es -1 si la rápida está por debajo de la lenta (bajista), 1 si está por encima (alcista)
    estado_actual = 1 if media_rapida > media_lenta else -1

    # Cruce ALCISTA: rápida cruza por ENCIMA de lenta
    if estado_cruce_previo == -1 and estado_actual == 1:
        # FILTRO: El cruce debe ocurrir por encima de la media de tendencia
        if media_lenta > media_filtro:
            print("\n[SEÑAL] ¡Cruce ALCISTA validado por filtro de tendencia! ✅")
            return "BUY", estado_actual
        else:
            print("\n[FILTRO] Cruce alcista ignorado (debajo del filtro).")
    
    # Cruce BAJISTA: rápida cruza por DEBAJO de lenta
    if estado_cruce_previo == 1 and estado_actual == -1:
        # FILTRO: El cruce debe ocurrir por debajo de la media de tendencia
        if media_lenta < media_filtro:
            print("\n[SEÑAL] ¡Cruce BAJISTA validado por filtro de tendencia! ✅")
            return "SELL", estado_actual
        else:
            print("\n[FILTRO] Cruce bajista ignorado (encima del filtro).")

    return "NINGUNA", estado_actual

def ejecutar_operacion(direccion):
    """Hace clic en el botón de operación y en el de confirmación."""
    boton = zonas.get("boton_buy") if direccion == "BUY" else zonas.get("boton_sell")
    boton_confirmar = zonas.get("boton_confirmar")

    if not boton or not boton_confirmar:
        err(f"No se pueden ejecutar operaciones. Falta calibrar botones.")
        return False
    
    try:
        info(f"Ejecutando operación de {direccion}...")
        pyautogui.click(boton)
        time.sleep(0.5) # Pausa antes de confirmar
        pyautogui.click(boton_confirmar)
        info("¡Operación enviada!")
        return True
    except Exception as e:
        err(f"Error al hacer clic en los botones: {e}")
        return False

# --------------------------- Bucle Principal del Bot ---------------------------
def orquestador_principal():
    global bot_activo, mercado_actual_index
    
    historial_precios = deque(maxlen=LONGITUD_MEDIA_FILTRO)
    estado_cruce = 0

    while bot_activo:
        info(f"Analizando Mercado #{mercado_actual_index + 1}...")
        tiempo_inicio_busqueda = time.time()
        señal_encontrada = False

        while bot_activo and not señal_encontrada:
            # 1. Comprobar si se ha excedido el tiempo de búsqueda
            if time.time() - tiempo_inicio_busqueda > TIEMPO_MAX_BUSQUEDA_SEGUNDOS:
                warn(f"Tiempo de búsqueda ({TIEMPO_MAX_BUSQUEDA_SEGUNDOS}s) excedido. Cambiando de mercado.")
                break # Sale del bucle de búsqueda para cambiar de mercado

            # 2. Obtener precio y analizar
            precio_actual = obtener_precio_actual_del_grafico()
            if precio_actual is not None:
                historial_precios.append(precio_actual)
                datos_necesarios = f"{len(historial_precios)}/{LONGITUD_MEDIA_FILTRO}"
                sys.stdout.write(f"\r🧐 Recopilando datos... ({datos_necesarios})")
                
                señal, nuevo_estado = analizar_mercado(historial_precios, estado_cruce)
                estado_cruce = nuevo_estado

                if señal != "NINGUNA":
                    # 3. Si hay señal, ejecutar operación
                    if ejecutar_operacion(señal):
                        info(f"Pausa de {PAUSA_POST_OPERACION_SEGUNDOS}s después de la operación.")
                        countdown(PAUSA_POST_OPERACION_SEGUNDOS, "Continuando en: ")
                    else:
                        err("Fallo al ejecutar la operación. Continuando...")
                        time.sleep(5)
                    
                    señal_encontrada = True # Marca para salir del bucle de búsqueda
            else:
                sys.stdout.write("\r🧐 Buscando precio en pantalla...")
                time.sleep(1) # Pequeña pausa si no se encuentra el precio

            sys.stdout.flush()
            time.sleep(0.5) # Pausa entre cada captura para no sobrecargar la CPU

        # 4. Cambiar de mercado
        if bot_activo and zonas['mercados']:
            mercado_actual_index = (mercado_actual_index + 1) % len(zonas['mercados'])
            siguiente_mercado = zonas['mercados'][mercado_actual_index]
            pyautogui.click(siguiente_mercado)
            time.sleep(2) # Espera a que cargue el nuevo mercado
            historial_precios.clear() # Limpiar historial para el nuevo mercado
            estado_cruce = 0
        elif not zonas['mercados']:
            warn("No hay mercados configurados para rotar. Reanalizando el mismo gráfico.")
            countdown(10, "Reintentando en: ")

    info("Bot detenido.")

# --------------------------- Inicio del Script ---------------------------
def iniciar_bot():
    global bot_activo
    if not bot_activo:
        bot_activo = True
        thread = threading.Thread(target=orquestador_principal, daemon=True)
        thread.start()
        print_h("🚀 Bot iniciado. Cierra esta ventana para detenerlo.")

if __name__ == "__main__":
    try:
        configurar_zonas()
        
        # Verificación de configuración mínima
        if any(zona is None for zona in [zonas["zona_vela"], zonas["boton_buy"], zonas["boton_sell"], zonas["boton_confirmar"]]):
            err("No se definieron todas las zonas necesarias. El script se cerrará.")
            sys.exit(1)

        print("\n✅ Configuración completada.")
        countdown(5, "Iniciando bot en: ")
        iniciar_bot()

        # Mantener el script principal vivo
        while True:
            time.sleep(1)

    except KeyboardInterrupt:
        print("\n🛑 Detención solicitada por el usuario (Ctrl+C).")
        bot_activo = False
    except Exception as e:
        err(f"Se produjo un error inesperado: {e}")
        bot_activo = False
    finally:
        info("Programa finalizado.")
