# Prototipo (tal como se ejecutó)

Orden de ejecución (rutas relativas a una carpeta de trabajo `WORK` con subcarpetas `pose/` y `ball/`):

    uv venv -p 3.11 venv && uv pip install -p venv/bin/python "mediapipe==0.10.14" "numpy<2" opencv-python-headless scipy
    venv/bin/python pose_extract.py IMG_4660.mov pose/poses.json pose/debug.mp4
    ffmpeg -ss 1.5 -i IMG_4660.mov -frames:v 1 ball/ref.png        # fotograma de referencia (= frame 90)
    # calibración: ver SPEC.md §5.2 (los 5 puntos y el resultado están en data/cam.json -> copiar a ball/cam.json)
    venv/bin/python register.py IMG_4660.mov pose/poses.json ball/H.json 90
    venv/bin/python ball_detect.py IMG_4660.mov ball/cands.json 270 470
    venv/bin/python ball_track.py ball/cands.json pose/poses.json ball/tracks.json
    venv/bin/python fit_ball4.py "$WORK"                            # usa fit_ball.py internamente -> ball/scene.json

Visor: copiar `ball/scene.json` como `viewer/poses.json` y un vídeo ligero como `viewer/punto.mp4`
(`ffmpeg -i IMG_4660.mov -vf scale=960:-2 -c:v libx264 -crf 26 -c:a aac -b:a 64k punto.mp4`), y servir la carpeta
con `python -m http.server`. `data/scene_example.json` es el resultado final obtenido.

`fit_ball4.py` contiene observaciones y fotogramas de eventos escritos a mano para este vídeo concreto.
