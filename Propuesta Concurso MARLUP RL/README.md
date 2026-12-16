# Propuesta: concurso interno «¿Quién entrena el mejor agente para MARLUP?»

**Estado:** propuesta para discusión. Aún sin fecha, jurado ni premios definidos.

Actividad interna de TECSpace en la que los miembros entrenan agentes de aprendizaje por refuerzo (RL, PPO) para
mantener nivelada la plataforma marina autoestabilizada **MARLUP** en el simulador MuJoCo, y comparan sus resultados
en una sesión presencial en el auditorio.

![Cartel](anuncios/A1_cartel_principal.jpg)

## Idea en una línea

Todos entrenan con el mismo algoritmo y el mismo entorno. **Lo único que cambia es la función de recompensa.**
Se compara qué comportamiento aprende cada agente y por qué.

## Objetivos

1. **Formar en RL aplicado** con un problema físico real. El foco en la recompensa enseña lo más difícil del RL:
   traducir un objetivo de ingeniería en una señal que el agente no pueda explotar.
2. **Acercar MARLUP a más miembros:** su modelo en MuJoCo y su problema de control.
3. **Cultura de experimentación:** probar hipótesis, comparar con una métrica común y explicar por qué algo funcionó o falló.
4. **Cohesión y captación:** equipos mixtos (veteranos y nuevos) y una puerta de entrada al área de control e IA.
5. **Dejar activos reutilizables:** entorno con recompensa enchufable, notebook de Colab, evaluador y un archivo de
   recompensas probadas.

## Alcance

**Dentro:**
- Entrenar y comparar agentes PPO cambiando solo la recompensa, que puede usar **todas las variables de estado** de MARLUP
  (base, pistones, mesa, velocidades). El actor mantiene una observación fija de 12 datos.
- Evaluación en mares ocultos con una métrica independiente de la recompensa: RMS y pico de la inclinación de la mesa,
  con el control clásico (cinemática inversa + PI) como vara de referencia.
- Una sesión en el auditorio: videos grabados por equipo proyectados junto al control clásico, tres minutos de
  exposición por equipo y análisis conjunto.
- Sin límite de cómputo; notebook de Colab para participar sin instalar nada.

**Fuera (primera edición):** cambiar la física, el algoritmo o la arquitectura de red; llevar los agentes al hardware real
(PIL); premios materiales o rúbrica formal.

## Reglas y puntaje (borrador)

- Fijos: entorno, lazo PI de los cilindros, observación y acción, algoritmo (PPO), arquitectura, número de pasos y semilla.
- Libre: la función de recompensa (y la nota de media página que explica la idea).
- Por cada mar de 40 s: 0 puntos si no completa; si completa, 60 % precisión (`1 − RMS/1°`) y 40 % pico
  (1 si ≤ 1°, baja a 0 en 3°). El puntaje es el promedio de 5 mares; desempata el menor RMS.
- La final usa mares sorteados por el jurado con una semilla que nadie conoce antes.
- Superar al control clásico es el mínimo para clasificar. Reconocimientos simbólicos: mejor puntaje, mejor mejora
  sobre el baseline y «comportamiento más interesante» (voto del público).

## Paquete para participantes (concepto)

Mínimo de archivos, para que cualquiera lo corra sin problemas como un problema de RL estándar:

```
marlup-rl/
├── README.md          # ~60 líneas: instalación, tres comandos, cómo entregar
├── marlup_rl.py       # ~1.600–1.800 líneas: entorno Gymnasium + wrapper de recompensa + entrenar/evaluar/probar
├── mi_recompensa.py   # ~40 líneas: lo único que edita el participante
└── flotador.stl       # malla del flotador (3,9 MB)
```

- `RecompensaExterna` es un `gymnasium.Wrapper` que reemplaza la recompensa del entorno por la del participante; el
  entorno expone un diccionario con nombres (`mesa_roll`, `x_pistones`, `u`, …) para escribirla de forma legible.
- Subcomandos: `entrenar`, `evaluar equipo.zip`, `probar` (200 pasos y «OK»).
- Los videos del auditorio los graban los organizadores con el repositorio completo; los participantes no necesitan
  las piezas visuales.
- Las líneas son una estimación (el código fuente actual de esos módulos suma ~3.200 líneas); alternativa: dos
  archivos de ~1.100 y ~600 líneas.

## Calendario sugerido

| Semana | Qué pasa |
|---|---|
| 1 | Kickoff de 30 min: se explica el entorno, se corre el baseline y se arman equipos. |
| 2–3 | Entrenamiento libre. Tabla de práctica abierta en el canal del grupo. |
| 4 | Final en el auditorio: el jurado sortea la semilla, evalúa en vivo y se proyectan los videos. |

## Riesgos y decisiones pendientes

- **Explotar huecos de la recompensa** (p. ej. quedarse quieto donde se gana puntaje): los mares ocultos ayudan y
  descubrirlos es parte del aprendizaje.
- **Niveles muy distintos en RL:** el kickoff con equipos mixtos lo reduce.
- Por definir: audiencia (todo TECSpace o solo quien ya usa Python), responsable y jurado, fecha, premios y la métrica
  de éxito del evento (p. ej. cuántas personas logran superar al control clásico).

## Material de difusión

Cinco imágenes de borrador generadas con IA (Gemini) a partir de los renders de MARLUP, sin fechas ni premios.
Pendiente: reemplazar el texto «TECSpace» por el logo oficial y corregir la tilde y el signo de apertura del cartel A1
(«¿QUIÉN ENTRENA…?»).

| Archivo | Formato | Uso |
|---|---|---|
| `anuncios/A1_cartel_principal.jpg` | 4:5 | Cartel principal |
| `anuncios/A2_recompensa.jpg` | 1:1 | Publicación sobre la función de recompensa |
| `anuncios/A3_ola_vs_ia.jpg` | 16:9 | Banner: control clásico vs. agente de IA |
| `anuncios/A4_auditorio.jpg` | 16:9 | La final en el auditorio |
| `anuncios/A5_convocatoria_historia.jpg` | 9:16 | Historia de Instagram |

## Código relacionado

El modelo de MuJoCo y el entrenamiento de referencia viven en
[`TECSPACE-CR/MARLUP-CONTROL-LAB`](https://github.com/TECSPACE-CR/MARLUP-CONTROL-LAB) (`MODELOS/MUJOCO`).
