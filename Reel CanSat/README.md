# Reel CanSat: una misión de principio a fin (TECSPACE)

Reel vertical de 58 s (9:16, 24 cuadros por segundo) que explica la misión de un CanSat: un dron lo suelta, mide su inclinación, temperatura y presión, transmite por radio, abre el paracaídas y aterriza. Todo está modelado y animado en Blender.

![Tomas del reel](renders/tomas.jpg)

**Video:** [reel_cansat_previa_540x960.mp4](reel_cansat_previa_540x960.mp4)

> **Estado:** es una vista previa; la versión final irá a 1080 × 1920. El CanSat todavía no se ha fabricado ni volado: no se debe publicar que «funciona» o que está «probado». Las gráficas son datos de ejemplo y el campo de la antena es calculado, no medido.

## Imágenes listas para publicar (`renders/`)

| Portada | Por partes | Despiece |
|---|---|---|
| ![Portada](renders/portada.png) | ![Por partes](renders/explosionada.png) | ![Despiece](renders/despiece.png) |

| Placas | Detalle |
|---|---|
| ![Placas](renders/electronica.png) | ![Detalle](renders/detalle.png) |

Falta actualizarlas con el cable del GPS y la etiqueta del microcontrolador, que ya están en la escena.

## Guion

| Toma | Duración | Qué se ve | Voz |
|---|---|---|---|
| t01 | 4 s | El dron lo suelta | En cinco segundos, esto abre un paracaídas. O se estrella. |
| t02 | 4,5 s | Junto a una lata, con medidas | Es un CanSat: un satélite de práctica que cabe en una lata. |
| t03 | 7 s | Rayos X: la corriente se divide | Una batería lo alimenta todo: 3,3 voltios para pensar, 5 para mover. Y un sensor vigila el consumo. |
| t04 | 4 s | Sube el dron, la antena lo sigue | Un dron lo sube. En tierra, la antena lo sigue. |
| t05 | 1,75 s | Caída | ¡Y se suelta! |
| t06 | 3 s | Macro del chip de inclinación | Este chip, de 3 milímetros, |
| t07 | 4 s | Ejes y horizonte artificial | siente cada giro, igual que el de un teléfono. |
| t08 | 5,25 s | Aire sobre el sensor | Otro mide temperatura y presión. Con la presión, calcula a qué altura va. |
| t09 | 5 s | Onda en 3D: color = signo, transparencia = amplitud | Y todo viaja por radio, sin internet: así se propaga su señal. |
| t10 | 4 s | La señal llega a la estación | Sale hacia todos lados, para que lo escuchen aunque gire. |
| t11 | 6,25 s | Puerta, paracaídas e inflado | Ahora sí: el motor gira la puerta. ¡Sale el paracaídas! Y frena. |
| t12 | 4 s | Aterrizaje | Una lata, tres placas y una sola oportunidad. |
| t13 | 5,25 s | Vista por partes y logo | Todavía no ha volado. ¿Qué parte harías vos? |

## Cómo volver a generarlo

En un Google Colab con GPU T4, sube el contenido de `render/` a la misma carpeta y ejecuta:

```python
import os, colab_render
!apt-get -qq install -y fonts-lato libxi6 libxxf86vm1 libxfixes3 libxrender1 libgl1 libxkbcommon0 libsm6 libice6
os.environ["BLENDER"] = colab_render.instala_blender()
!python colab_reel.py                                        # cuadros/  (unos 25 min a 540 x 960)
!pip install -q -U qwen-tts && python colab_voz.py ella      # voz_ella/
!python montaje.py voz_ella mision.mp4                       # une todo, con subtítulos y efectos
```

- `--alto 1920` da la calidad final; `--tomas t02 --cuadros 30,60` prueba solo unos cuadros.
- La voz y la música de este video ya están en `audio/`. Para usarlas, copia `voz_ella/` junto a los scripts y convierte la música: `ffmpeg -i musica.mp3 -ar 48000 musica.wav`. Sin `musica.wav`, el montaje sintetiza una propia.
- Para generar otra música, sigue los pasos al inicio de `colab_musica.py`: necesita un entorno aparte y la GPU libre.
- Los rótulos 3D usan Bahnschrift, que viene con Windows y no se incluye aquí. En Colab hay que asignar otra fuente a los textos antes de renderizar.
- `animacion.py` crea `reel.blend` a partir del diseño del CanSat, que está en el repositorio privado `CANSAT`. Para cambiar cámaras o tiempos basta con abrir `reel.blend`.

## Herramientas y licencias

| Parte | Herramienta | Licencia |
|---|---|---|
| Voz sintética, diseñada por descripción (no imita a nadie) | Qwen3-TTS | Apache 2.0 |
| Música generada | ACE-Step 1.5 | MIT |
| Efectos de sonido | `sonido.py`, sintetizados | propios |
| Campo de la antena | `simulacion/`, método de momentos | propio |
