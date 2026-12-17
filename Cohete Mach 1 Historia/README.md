# Cohete a Mach 1 en 3D con propulsión (historia de Instagram)

Simulación de un cohete a Mach 1 hecha con JAX: Euler compresible 3D (HLL + MUSCL-minmod + RK2), cohete vertical con
cuatro aletas y un chorro de escape supersónico subexpandido (M≈1,4; presión 1,8× la ambiente). El render es 3D real
(ray-marching en JAX): ondas de choque como volumen translúcido, gases calientes emisivos, cohete sombreado y cámara
orbitando el eje. Formato **1080×1920 (9:16)**, 2 s a 30 fps, con textos dentro de las zonas seguras de historias.

![previsualización](previsualizacion.png)

## Archivos
- `cohete_mach1_3d.py`: solver + render. Variables de entorno: `RES` (celdas por unidad, 120 = 480×240×240), `FRAMES`, `IMG` (ancho en px), `ORBIT` (grados), `STEPS` (muestras por rayo), `PREVIEW=1` (solo una imagen, sin video), `OUT`.
- `cohete_mach1_3d_colab.ipynb`: notebook listo para Colab (GPU).
- `previsualizacion.png`: un cuadro (t=4,00) de la corrida local gruesa.

## Estado y límites (leer antes de usar)
- La previsualización sale de una corrida **local en CPU con malla gruesa** (`RES=30`, 120×60×60, render 720×1280). El cohete se ve escalonado por la resolución.
- **Aún no hay video**: en CPU el render cuesta ~5 min por cuadro a 720×1280, así que el video de 60 cuadros requiere GPU (Colab). La corrida fina (`RES=120`) en GPU **no está probada**: los tiempos (~20–40 min en T4) y la memoria (~6–10 GB) son estimaciones.
- Defectos conocidos de la previsualización: el chorro se ve celeste pálido en vez de naranja caliente (umbral de calor por ajustar) y el texto inferior se solapa con él.
- Modelo simplificado: Euler sin viscosidad, cuerpo sólido por penalización, fronteras transmisivas, arranque impulsivo y tobera como celdas de estado fijo.

## Uso
```bash
pip install jax matplotlib imageio imageio-ffmpeg scipy
RES=30 FRAMES=60 PREVIEW=1 OUT=salida python cohete_mach1_3d.py   # solo imagen
RES=120 FRAMES=60 OUT=salida python cohete_mach1_3d.py            # video (GPU recomendada)
```
