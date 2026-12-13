import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "IMG_4660.yaml"
PROTO_CAM = ROOT / "configs" / "IMG_4660.cam.json"
REF_SCENE = ROOT / "tests" / "reference" / "IMG_4660.scene.json"  # prototipo (scene_example.json)
REF_SCENE_V2 = ROOT / "tests" / "reference" / "IMG_4660.scene_v2.json"  # paso 1: red anclada y golpes continuos


@pytest.fixture(scope="session")
def cfg():
    from tt3d.config import load_config
    return load_config(CONFIG)


@pytest.fixture(scope="session")
def sample_run(cfg):
    """Ejecuta el pipeline completo sobre el vídeo de ejemplo (con caché en runs/IMG_4660).

    Necesita la variable de entorno TT3D_SAMPLE_VIDEO con la ruta a IMG_4660.mov."""
    video = os.environ.get("TT3D_SAMPLE_VIDEO")
    if not video or not Path(video).exists():
        pytest.skip("define TT3D_SAMPLE_VIDEO con la ruta a IMG_4660.mov")
    from tt3d.pipeline import Pipeline
    out = Path(os.environ.get("TT3D_RUN_DIR", ROOT / "runs" / "IMG_4660"))
    return out, Pipeline(video, cfg, out).run()
