# Cohete a Mach 1 en 3D con propulsión — historia de Instagram

Guía para **Jeanpaul**: cómo correr esto en Colab y cómo configurar el resultado final usando las previsualizaciones.

Simulación en JAX de un cohete vertical a Mach 1 (Euler compresible 3D, cuatro aletas) con un chorro de escape supersónico.
El render es 3D real: ondas de choque como volumen translúcido, gas caliente emisivo, cohete sombreado y cámara que orbita el eje.
Salida final: **video 1080×1920 (9:16), 2 s, 30 fps**, pensado para verse en celular.

![galería de previsualizaciones](previsualizaciones/galeria.png)

## Qué hay en esta carpeta
| Archivo | Para qué sirve |
|---|---|
| `cohete_mach1_3d_colab.ipynb` | El notebook. Es lo único que necesitas abrir en Colab. |
| `cohete_mach1_3d.py` | Solver + render. El notebook ya lo trae incrustado; solo se edita si quieres cambiar la física o la geometría. |
| `previsualizaciones/` | Imágenes de ejemplo con la configuración exacta de cada una (ver más abajo). |
| `previsualizacion.png` | Primer cuadro de prueba, con textos. |

## Estado (léelo antes de empezar)
- Todo lo que ves en las previsualizaciones salió de una corrida **local en CPU con malla gruesa** (`RES=30`, 120×60×60 celdas) y render pequeño (360×640). En Colab con `RES=120` (480×240×240) el cohete y los choques saldrán bastante más nítidos.
- **La corrida fina en GPU de Colab no se ha probado todavía.** Los tiempos y la memoria que se mencionan abajo son estimaciones, no mediciones. Si algo falla, avisa con el mensaje de error.
- El **video final aún no se ha generado**: en CPU cada cuadro a 720×1280 tarda unos 5 minutos, por eso hace falta la GPU de Colab.
- Defecto conocido: el chorro se ve celeste pálido en vez de naranja caliente. `07_chorro_visible` lo calienta un poco (tono beige), pero sigue lejos de naranja: con la malla gruesa el gas se mezcla y se enfría. Con `RES=120` debería verse más caliente, pero **no está probado**.

## Cómo correrlo en Colab (paso a paso)
1. Entra a <https://colab.research.google.com> con tu cuenta de Google.
2. **Archivo → Subir cuaderno** y elige `cohete_mach1_3d_colab.ipynb` (si el repo es accesible desde tu cuenta de GitHub, también sirve *Archivo → Abrir cuaderno → GitHub*).
3. **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU (T4)** y guarda.
4. Ejecuta las celdas **en orden** (botón ▶ de cada celda, o *Entorno de ejecución → Ejecutar todo* la primera vez, pero ver el punto 6):
   - **Celda 1**: instala dependencias y comprueba que hay GPU. Si falla el `assert`, no activaste la GPU (paso 3).
   - **Celda 2**: escribe `cohete_mach1_3d.py` en el entorno. No hace falta tocarla.
   - **Celda 3 (configuración)**: aquí eliges cámara, textos y colores. Es la única que vas a editar.
   - **Celda 4**: simula **una sola vez** y guarda el resultado en `vol.npz`. Es la parte lenta.
   - **Celda 5**: genera una **imagen de prueba en segundos** con tu configuración (sin volver a simular) y la muestra.
   - **Celda 6**: genera el **video final** 1080×1920 y lo descarga a tu computador.
5. **Flujo recomendado para ajustar el resultado:** ejecuta 1, 2, 3 y 4 una vez. Después **edita la celda 3 y repite solo las celdas 3 y 5** hasta que la imagen te guste. Recién entonces ejecuta la 6.
6. No uses *Ejecutar todo* para iterar: volvería a simular y a renderizar el video completo cada vez.

### Si algo falla
| Síntoma | Qué hacer |
|---|---|
| `assert ... platform == "gpu"` | No hay GPU. *Entorno de ejecución → Cambiar tipo → GPU (T4)* y vuelve a ejecutar desde la celda 1. |
| `RESOURCE_EXHAUSTED` / sin memoria | En las celdas 4 y 6 cambia `RES=120` por `RES=90` (360×180×180). |
| La celda 6 tarda demasiado | Baja `IMG=1080` a `IMG=720` y/o `STEPS=192` a `STEPS=128` en la celda 6 (menos resolución y menos muestras por rayo). |
| El video no se descarga | Descárgalo del panel de archivos de Colab (carpeta `salida/`). |
| La sesión se cierra a mitad | Colab gratuito corta sesiones inactivas o largas; vuelve a ejecutar desde la celda 1. |

## Parámetros de la celda 3 (qué cambia cada uno)
| Parámetro | Default | Efecto |
|---|---|---|
| `AZ_PREV` | `-40` | Solo imagen de prueba. Ángulo con que miras al cohete alrededor de su eje (0, 90, 180…). |
| `EL` | `12` | Elevación de cámara en grados. Positivo = desde arriba; negativo = desde abajo (se ve más el chorro). |
| `ORBIT` | `120` | Solo video. Cuántos grados da la vuelta la cámara en los 2 s. |
| `TEXTO` | `0` | `1` = pone título y leyendas de la historia; `0` = imagen limpia. |
| `HEAT_GAIN` | `22` | Opacidad del gas caliente del chorro. `0` lo oculta. |
| `HEAT_T0` | `1.15` | Temperatura desde la que brilla el gas. **Bajarla hace el chorro más visible** (ambiente 0.71, escape 2.57). |
| `SHOCK_GAIN` | `14` | Opacidad de las ondas de choque. |
| `SHOCK_T0` | `0.45` | Umbral de choques (0–1). **Subirlo deja solo los choques fuertes.** |

Solo en las celdas 4 y 6 (no en la 3): `RES` (resolución de la simulación), `IMG` (ancho en píxeles; el alto es ancho×16/9), `STEPS` (muestras por rayo: más = más fino y más lento), `FRAMES` (cuadros; 60 = 2 s a 30 fps).

## Previsualizaciones para decidir la configuración
Todas salen de **la misma simulación** (`RES=30`) y cambian solo la configuración indicada. Son 360×640 y malla gruesa: sirven para comparar **cámara, textos y colores**, no la nitidez final.

| Imagen | Parámetros que cambian | Qué se ve |
|---|---|---|
| ![01_base](previsualizaciones/01_base.png) | `AZ=-40 EL=12` | Configuración por defecto. Vista de tres cuartos, ligeramente desde arriba. |
| ![02_azimut_0](previsualizaciones/02_azimut_0.png) | `AZ=0 EL=12` | Otro lado del cohete. Útil para ver cómo cambia el perfil de las aletas. |
| ![03_azimut_90](previsualizaciones/03_azimut_90.png) | `AZ=90 EL=12` | Cuarto de vuelta: como el cohete es casi simétrico, cambia poco salvo por las aletas. |
| ![04_desde_arriba](previsualizaciones/04_desde_arriba.png) | `EL=40` | Cámara más alta: se ve mejor la lámina del choque de proa, el cohete se acorta. |
| ![05_desde_abajo](previsualizaciones/05_desde_abajo.png) | `EL=-20` | Cámara baja: el chorro de escape domina el encuadre. |
| ![06_con_textos](previsualizaciones/06_con_textos.png) | `TEXTO=1` | Con título y leyendas de la historia, dentro de las zonas seguras de Instagram. A este tamaño el texto sale pequeño; en 1080×1920 se lee bien. |
| ![07_chorro_visible](previsualizaciones/07_chorro_visible.png) | `HEAT_T0=0.85 HEAT_GAIN=45` | Más gas caliente visible: el chorro pasa de celeste a beige. Es el parámetro a mover si quieres un chorro más cálido. |
| ![08_choques_fuertes](previsualizaciones/08_choques_fuertes.png) | `SHOCK_T0=0.7 SHOCK_GAIN=28` | Solo los choques fuertes: imagen más limpia y oscura, casi sin ondas alrededor. |

Todas con `RES=30`, `FRAMES=60`, `IMG=360`, `STEPS=96`. Para reproducir una: `RES=30 FRAMES=60 PREVIEW=1 SAVE_VOL=vol.npz IMG=360 STEPS=96 OUT=. python cohete_mach1_3d.py` una vez, y luego `LOAD_VOL=vol.npz AZ=-40 EL=12 NAME=x.png OUT=. python cohete_mach1_3d.py` con los parámetros de la tabla (tarda unos 4 s).

## Usar Colab desde Claude Code (MCP `colab-mcp`)
Si prefieres que Claude Code ejecute el notebook por ti en vez de hacerlo a mano:

1. Debe estar configurado el servidor MCP **`colab-mcp`** en tu Claude Code. Comprueba que aparece y está conectado con el comando `/mcp` dentro de Claude Code. Si no aparece, hay que añadirlo a tu configuración de MCP (no está documentado aquí cómo se instala; depende de tu entorno).
2. Abre en Chrome un Colab con el notebook subido y la **GPU (T4)** activada, con sesión iniciada en tu cuenta de Google.
3. Pídele a Claude Code que se conecte a Colab. Internamente usa la herramienta **`open_colab_browser_connection`**: abre la conexión con la sesión de Colab del navegador y devuelve si lo logró (verdadero/falso). **Al conectar se habilitan herramientas adicionales para editar el notebook.**
4. Una vez conectado, dile qué quieres, por ejemplo: «ejecuta las celdas 1 a 4», «cambia `EL` a 30 y regenera la imagen de prueba» o «genera el video final».

Lo que **no está verificado**: los nombres exactos de las herramientas de edición que se habilitan tras conectar (solo se ve `open_colab_browser_connection` antes de conectar) y si el MCP puede descargar el video a tu disco; si no puede, descárgalo a mano del panel de archivos de Colab. Si la conexión devuelve falso, comprueba que la pestaña de Colab esté abierta y activa en el navegador conectado e inténtalo de nuevo.

## Versión 2D (primer prototipo)
En `version_2d/` está la versión inicial: Euler compresible **2D** (480×240) con el cohete como corte plano, horizontal, a Mach 1. No tiene propulsión ni render 3D.
Incluye `cohete_mach1.py`, el video de 2 s (`cohete_mach1.mp4`, horizontal, schlieren) y su último cuadro (`cohete_mach1_preview.png`).
Corre en segundos en CPU (unos 2,5 minutos en un portátil). Sirve para comprobar que el solver funciona antes de pasar a 3D.

## Límites del modelo
Euler sin viscosidad (sin capa límite), cuerpo sólido por penalización, fronteras transmisivas, arranque impulsivo, y la tobera es un grupo de celdas con estado fijo (sin geometría de campana). Es una ilustración cualitativa de choques y chorro, no una simulación de ingeniería validada.

## Correrlo sin notebook (opcional, local)
```bash
pip install jax matplotlib imageio imageio-ffmpeg scipy
RES=30 FRAMES=60 PREVIEW=1 IMG=360 STEPS=96 OUT=salida python cohete_mach1_3d.py    # una imagen
RES=120 FRAMES=60 OUT=salida python cohete_mach1_3d.py                              # video (GPU recomendada)
```
La lista completa de variables de entorno está en la cabecera de `cohete_mach1_3d.py`.
