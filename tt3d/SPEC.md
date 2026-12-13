# TT3D — Reconstrucción 3D de puntos de tenis de mesa a partir de un vídeo

Especificación para implementar en local (Linux/Windows con GPU NVIDIA RTX 3090, 24 GB).
La carpeta `prototype/` contiene un prototipo que **funciona** sobre un vídeo de ejemplo
(`IMG_4660.mov`: iPhone, 3840×2160, 60 fps, 8,3 s, cámara fija en trípode). El objetivo es
convertirlo en una herramienta robusta, automática y reutilizable para cualquier punto.

Lee primero el apartado "Estado del prototipo" y "Partes manuales": ahí está lo que hay que resolver.

---

## 1. Qué produce la herramienta

Entrada: un vídeo de un punto (cámara fija, mesa visible entera).

Salida:
1. `scene.json` con, por fotograma: 33 articulaciones 3D de cada jugador (metros, sistema de la mesa),
   posición 3D de la bola, y la lista de eventos (saque, botes, golpes, red) con su fotograma.
2. Un visor web 3D (three.js) sincronizado con el vídeo: cámara lenta, avance por fotograma,
   vistas predefinidas, estelas de pala y bola, marcas de bote.
3. Un resumen del punto: quién saca, nº de golpes, botes, alturas sobre la red, velocidades, quién gana.

## 2. Sistema de coordenadas (no cambiar)

- Origen en el centro de la mesa, a nivel del suelo.
- `X` a lo ancho de la mesa (±0,7625 m), `Y` hacia arriba (superficie a 0,76 m), `Z` a lo largo (±1,37 m).
- El jugador más cercano a la cámara está en `Z > 0`. Red en `Z = 0`, parte superior a 0,9125 m, postes en `X = ±0,915`.
- Este sistema coincide con three.js (Y arriba), así que el visor usa los datos tal cual.
- En `scene.json` las coordenadas se guardan en **milímetros enteros** para reducir tamaño.

## 3. Pipeline (estado del prototipo)

| Paso | Qué hace | Tecnología | Script del prototipo |
|---|---|---|---|
| 1 | Pose 3D de cada jugador, fotograma a fotograma, con recorte que sigue al jugador | MediaPipe Pose 0.10.14 (Python 3.11), OpenCV | `pose_extract.py` |
| 2 | Calibrar la cámara con puntos de la mesa y la red | OpenCV `solvePnP` + búsqueda de focal | (inline, ver §5) → `data/cam.json` |
| 3 | Comprobar si la cámara se mueve (homografía de cada fotograma al de referencia) | OpenCV ORB + `findHomography` (RANSAC) | `register.py` |
| 4 | Candidatos a bola: manchas pequeñas, claras y en movimiento | OpenCV, NumPy | `ball_detect.py` |
| 5 | Filtrar candidatos sobre los cuerpos y encadenar en trayectorias 2D | NumPy | `ball_track.py` |
| 6 | Colocar jugadores en el sistema de la mesa (rotación de cámara + pies en el suelo) y utilidades de proyección/física | NumPy, OpenCV | `fit_ball.py` |
| 7 | Reconstrucción 3D de la bola: botes anclados al plano de la mesa + arcos físicos (gravedad, arrastre, botes) ajustados a las observaciones 2D | SciPy `least_squares` | `fit_ball4.py` |
| 8 | Visor web | three.js r128 + OrbitControls (CDN), HTML/JS puro | `viewer/index.html` |

Resultados obtenidos en el vídeo de ejemplo:
- Calibración: error medio de reproyección ≈ 4 px; cámara a (1,95; 1,48; 4,45) m; focal ≈ 2950 px.
- Cámara fija (homografías ≈ identidad en todo el vídeo).
- Pose: jugador lejano detectado en 496/496 fotogramas, cercano en 464 (sale de cuadro al final).
- Bola: error mediano de reproyección 4–13 px por tramo. La tercera bola llega a la red a 0,91 m (cinta a 0,915) → coherente con el toque de red real.

### Notas importantes del prototipo
- `pose_extract.py` usa `mp.solutions.pose` (API "legacy"), que solo existe hasta MediaPipe ~0.10.14 y requiere Python ≤ 3.11.
  Las versiones nuevas usan la Tasks API y descargan modelos `.task`; en local eso no es problema.
- Las rutas están codificadas a mano (`SP = carpeta de trabajo`, `ball/…`, `pose/…`). Hay que convertir todo en un paquete con CLI y configuración.
- `fit_ball4.py` contiene **observaciones y fotogramas de eventos escritos a mano** para este vídeo (ver §4). No sirve para otro vídeo sin automatizar eso.
- `pose_to_scene.py` es la versión antigua de colocación de jugadores (alineación aproximada); la buena está en `fit_ball.py` (usa la cámara calibrada). Se puede eliminar.

## 4. Partes manuales que hay que automatizar (prioridad alta)

En el prototipo, estas decisiones las tomó una persona (o un modelo multimodal) mirando fotogramas:

1. **Puntos de calibración**: las 3 esquinas visibles de la mesa y los 2 extremos superiores de la red se marcaron a mano
   (`[857,1321], [1933,1415], [2431,1146], [1328,1099], [2338,1162]` en el vídeo de ejemplo).
   → Automatizar: segmentar la superficie azul/verde de la mesa, detectar sus bordes y líneas blancas
   (Hough / ajuste de cuadrilátero), y la cinta de la red. Validar con el error de reproyección.
   Alternativa mínima: una pequeña UI donde el usuario hace 5 clics una sola vez por cámara.
2. **Qué trayectoria es la bola**: el detector genera ~100 candidatos/fotograma (camisetas, zapatillas, brazos).
   → Sustituir por un detector entrenado: **TrackNet (v2/v3)** o **YOLOv8/YOLO11** pequeño entrenado en bola de tenis de mesa,
   con entrada de 3 fotogramas consecutivos. Etiquetar unos cientos de fotogramas propios si los modelos públicos fallan.
3. **Fotogramas de eventos** (contacto de saque, botes, golpes, red): en el ejemplo se fijaron a mano
   (`serve=326, bote1=335, bote2=361, resto=378, bote3=398, tercera=416, red=429`).
   → Automatizar combinando:
   - **Audio**: picos transitorios (golpe de pala, bote en mesa y toque de red tienen firmas distintas). Clasificador sencillo sobre espectrogramas.
   - **Cinemática 2D de la bola**: cambios bruscos de dirección (golpes) y mínimos locales de altura en la imagen sobre la zona de la mesa (botes).
   - **Proximidad bola–mano/pala** de cada jugador para atribuir golpes.
4. **Segmentación del punto en tramos** (golpe → bote(s) → golpe) a partir de esos eventos, y elección del número de botes por tramo.

## 5. Detalle de los algoritmos que funcionan

### 5.1 Pose
- Por jugador: ROI inicial (fracciones del fotograma) → pose → nueva ROI = caja de las articulaciones con margen (×0,85 ancho, ×0,75 alto).
- `static_image_mode=True`, `model_complexity=1` (en local probar 2 = heavy, o sustituir por RTMPose/ViTPose + lifting 3D, p. ej. MotionBERT).
- Corte de seguimiento si la cadera salta > 8 % del ancho de imagen entre fotogramas (se fue a otra persona).
- Suavizado: media móvil de 5 fotogramas.
- Para producción: usar detector de personas (YOLO) + tracker (ByteTrack) para asignar identidades, en vez de ROIs.

### 5.2 Calibración
- Puntos 3D: esquinas `(±0,7625; 0,76; ±1,37)` y tops de red `(±0,915; 0,9125; 0)`.
- Intrínsecos: centro óptico en el centro de imagen, sin distorsión, focal desconocida → barrer f ∈ [1500, 6000] px,
  `solvePnP` (SQPNP + refinado ITERATIVE) para cada f y quedarse con el menor error de reproyección.
- Validación visual: proyectar contorno de mesa, línea central, red y un rectángulo en el suelo sobre el fotograma.

### 5.3 Jugadores en el sistema de la mesa
- MediaPipe `pose_world_landmarks` están en ejes de cámara (x derecha, y abajo, z hacia delante) y centrados en la cadera.
- Rotación al sistema mesa: `p_mesa = Rᵀ · p_cam` (R de `solvePnP`).
- Traslación: punto de pie más bajo en la imagen → rayo desde la cámara → intersección con el suelo (y = 0). Suavizado ±6 fotogramas.
- Ajustar en Y para que el pie más bajo quede en el suelo.
- Pala estimada = muñeca + 17 cm en la dirección codo→mano (no medida).

### 5.4 Bola
- Candidatos (a media resolución): `min(|f−f₋₂|, |f−f₊₂|) > 25` AND (blanco: V>150, S<70 | naranja), área 6–220 px, forma compacta.
- Descartar candidatos a < 50 px de un hueso del cuerpo o < 80 px de la cabeza (de la pose 2D).
- Física: g = 9,81; arrastre `a = −k|v|v` con k ≈ 0,14 (bola 2,7 g, Ø40 mm); bote en la mesa con restitución vertical 0,88 y factor horizontal 0,8; integración con 12 subpasos por fotograma.
- Reconstrucción por tramos (lo que funcionó; los ajustes libres sin anclajes divergían por la ambigüedad de profundidad monocular):
  1. Cada **bote** = intersección del rayo de la bola en el fotograma del bote con el plano `y = 0,78` (superficie + radio).
  2. Tramo bote→bote: velocidad inicial resuelta por "shooting" (llegar al siguiente bote en N fotogramas).
  3. Tramo golpe→bote: punto de golpe libre con prior gaussiano (σ ≈ 0,2–0,35 m) cerca de la pala del jugador; ajuste a las observaciones 2D.
  4. Tramo bote→golpe: desde el bote, velocidad libre ajustada a observaciones + prior de llegada a la pala.
  5. Toque de red: tramo que termina en `Z = 0`; el tramo siguiente arranca en la red con velocidad libre.
- Métrica de calidad: error de reproyección por tramo (mediana y máximo). Objetivo < 10 px de mediana.

## 6. Arquitectura propuesta para la versión local

```
tt3d/
  pyproject.toml          # Python 3.11, uv
  tt3d/
    cli.py                # tt3d run video.mp4 --out runs/xxx
    config.py             # parámetros (pydantic / yaml)
    io/video.py           # lectura de fotogramas, audio (ffmpeg)
    calib/table.py        # detección de mesa + solvePnP (+ UI de clics como fallback)
    pose/players.py       # detección + tracking + pose 3D
    ball/detect.py        # TrackNet/YOLO + fallback heurístico
    ball/track.py         # enlace de detecciones
    events/audio.py       # detección de golpes/botes por audio
    events/fuse.py        # fusión audio + cinemática → eventos
    ball/physics.py       # simulador + ajuste por tramos
    scene/export.py       # scene.json
    report/summary.py     # resumen del punto (texto/JSON)
  viewer/                 # visor three.js (servir con un servidor estático local)
  tests/                  # tests con el vídeo de ejemplo y valores esperados de §3
```

Requisitos:
- Ejecutable con un solo comando por vídeo. Todo cacheado por etapa (no recalcular pose si ya existe).
- Imágenes de depuración por etapa (overlay de calibración, pose, candidatos, trayectoria ajustada vs observada).
- Usar GPU donde aporte (pose, detector de bola). Todo debe funcionar también en CPU (más lento).
- Tests de regresión con el vídeo de ejemplo: la calibración debe dar error < 6 px; la bola debe tener 2 botes en el saque
  (en `Z<0` y luego `Z>0`), 1 bote en el resto (`Z<0`), y la tercera bola debe cruzar `Z=0` con altura ≤ 0,93 m.

## 7. Orden de trabajo sugerido

1. Reestructurar el prototipo en el paquete de §6 y reproducir los resultados de §3 con el vídeo de ejemplo (con los valores manuales como configuración).
2. UI mínima de calibración por clics + calibración automática de la mesa.
3. Detección de eventos por audio + cinemática; eliminar los fotogramas escritos a mano.
4. Detector de bola entrenado (TrackNet/YOLO); eliminar la selección manual de trayectorias.
5. Pose mejor (modelo heavy o RTMPose + lifting) y tracking de identidades.
6. Efecto de la bola (fuerza de Magnus) en la física; estimar giro a partir de la curvatura.
7. Resumen automático del punto y visor con selector de puntos.

## 8. Limitaciones conocidas

- Una sola cámara: la profundidad de la bola solo es fiable donde hay anclajes (botes, red); cerca de los golpes puede variar ±0,3–0,5 m.
- El efecto de la bola no se modela; las velocidades son aproximadas.
- La pala no se detecta; se dibuja en la mano.
- Con 60 fps la bola en los golpes rápidos aparece como estela; ayuda grabar a 120–240 fps.
