# Render cinemático de MARLUP (modelo matemático)

Render en formato historia de Instagram (1080x1920) del **modelo cinemático** de la plataforma Stewart 6-GDL sobre el mar:
superficie del oleaje con mapa de color, curvas de nivel y malla, anillos R_B = 1000 mm y R_T = 507 mm, las 6 patas, los sistemas
coordenados {W}, {B} y {P}, el centro de masa del cohete (blanco y negro, semitransparente) y los ejes de rotación.

La cámara y el instante son los del render fotorrealista de Blender (`render_story` del manifiesto): el cuadro k usa t = 12 + k/30 s,
así que el video coincide cuadro a cuadro con `marlup_v2_12s.mp4` y permite transicionar entre el mundo real y el matemático.

## Archivos

| Archivo | Qué es |
|---|---|
| `render_cinematico.py` | Renderer propio (proyección en matplotlib, sin Blender). Lee en solo lectura `../MUJOCO/datos_render`. |
| `video_transiciones.py` | Montaje de 12 s con 4 transiciones (A barrido de escáner, B mosaico digital, C blueprint de bordes, D glitch RGB). |
| `salida/marlup_cinematico_12s.mp4` | Solo el modelo matemático, 360 cuadros a 30 fps. |
| `salida/marlup_transiciones_v2_12s.mp4` | Montaje real <-> matemático con las transiciones. |
| `salida/sonido_transiciones.html` | Seis estilos de sonido con graves, sintetizados en Web Audio, más una capa de olas que solo suena en las escenas del render real. Descarga WAV. |

## Uso

```
python -B render_cinematico.py --solo 06_plano_dual          # un cuadro (~10 s)
python -B render_cinematico.py --video --workers 10          # 360 cuadros en paralelo (~17 min) y mp4
python -B video_transiciones.py                              # montaje con transiciones (necesita ../render_colab/video_final/marlup_v2_12s.mp4)
```

Requiere `numpy`, `scipy`, `matplotlib`, `trimesh`, `opencv-python`, `Pillow`, `contourpy` y `ffmpeg`. Los datos de la simulación
(`MUJOCO/datos_render`) se regeneran con `MUJOCO/simular_stewart.py`.
