# TT3D

Reconstrucción 3D de puntos de tenis de mesa a partir de un vídeo con cámara fija. Especificación completa en
[SPEC.md](SPEC.md); el prototipo original se conserva en [prototype/](prototype/) como referencia.

Dos modos: **partido completo** (`tt3d pipeline`, automático salvo los 6 clics de la mesa) y **punto suelto**
(`tt3d run`, con los valores manuales del vídeo de ejemplo en [configs/IMG_4660.yaml](configs/IMG_4660.yaml)).

## Instalación (Windows)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
```

Python 3.11 es obligatorio: `mp.solutions.pose` solo existe hasta MediaPipe 0.10.14.

Para partidos completos hace falta una GPU NVIDIA, PyTorch con CUDA y el extra `gpu` (ver los comentarios de
[pyproject.toml](pyproject.toml)).

## Uso

### Partido completo

```powershell
.venv\Scripts\tt3d pipeline configs\mi_partido.match.yaml --run runs\mi_partido
```

La plantilla es [configs/example.match.yaml](configs/example.match.yaml). Los pesos del detector de bola no están en
el repositorio: se entrenan con `tt3d ball-data` y `tt3d ball-train` y se esperan en `models/ballnet.pt`. La red
2D → 3D se entrena una sola vez para cualquier cámara, con peloteos sintéticos
(`python -m tt3d.lift.universal --out runs/universal/lift.pt`, alrededor de una hora en una RTX 3090); si no está, se
entrena una para la cámara de cada partido. Desde la aplicación del marcador se
lanza todo esto con un botón.

### Punto suelto

```powershell
.venv\Scripts\tt3d run IMG_4660.mov --config configs\IMG_4660.yaml --out runs\IMG_4660
.venv\Scripts\tt3d viewer runs\IMG_4660 --video IMG_4660.mov --serve 8000
```

Cada etapa se guarda en `runs/<nombre>/` y no se recalcula si ya existe; `--force pose,ball_track` (o `all`)
fuerza las que se indiquen. Etapas: `ref`, `calib`, `pose`, `register`, `ball_detect`, `ball_track`;
`reconstruct` es rápida y se ejecuta siempre. `results.json` reúne las métricas de SPEC §3.

| Salida | Contenido |
|---|---|
| `calib/cam.json`, `calib/overlay.jpg` | cámara y mesa/red/suelo proyectados sobre el fotograma de referencia |
| `pose/poses.json`, `pose/debug.mp4` | pose por jugador y vídeo con las ROIs |
| `register/info.json` | desplazamiento de la imagen por homografía (cámara fija ⇒ ≈ 0 px) |
| `ball/cands.json`, `ball/tracks.json`, `ball/tracks.jpg` | candidatos a bola y trayectorias 2D |
| `scene/scene.json`, `scene/fit.jpg` | escena final (mm) y bola ajustada vs observada |
| `results.json` | calibración, registro, pose, error por tramo y comprobaciones |

## Estructura

```
tt3d/
  cli.py  pipeline.py  config.py  geometry.py  debug.py
  io/video.py            lectura de vídeo, vídeo ligero para el visor
  calib/table.py         solvePnP + barrido de focal, overlay
  calib/register.py      homografías al fotograma de referencia
  pose/players.py        MediaPipe Pose con ROI que sigue al jugador
  pose/placement.py      jugadores en el sistema de la mesa, pala estimada
  ball/detect.py         candidatos (diferencia temporal + color)
  ball/track.py          trayectorias 2D
  ball/physics.py        vuelo con gravedad, arrastre y botes
  ball/reconstruct.py    reconstrucción por tramos anclados (port de fit_ball4.py)
  scene/export.py        scene.json
  report/summary.py      métricas y comprobaciones
viewer/index.html        visor three.js
```

## Tests

```powershell
.venv\Scripts\python -m pytest                       # sin vídeo (≈ 2 min)
$env:TT3D_SAMPLE_VIDEO = "C:\ruta\IMG_4660.mov"; .venv\Scripts\python -m pytest   # + regresión con el vídeo
```

## Diferencias con el prototipo

- La **tercera bola llega de verdad a la red**: el prototipo la dejaba en Z ≈ −1,0 m y forzaba el tramo
  siguiente a empezar en Z = 0 (salto de 1,1 m en el fotograma 429); sus "0,91 m en la red" eran la altura de ese
  último punto. Ahora el toque de red se ancla como los botes (rayo ∩ Z = 0) y la bola cruza a 0,895 m.
  `results.json → ball_checks` lo comprueba (`third_ball_crosses_net`, `frame_jumps_over_0.25m`).
- Los golpes son continuos (salto máximo entre fotogramas 0,20 m) y sus fotogramas se afinan ±4 alrededor de los
  de la configuración.
