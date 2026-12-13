"""Configuración de la herramienta (YAML validado con pydantic).

Los valores por defecto son los del prototipo. Lo específico de cada vídeo (ROIs de los jugadores,
puntos de calibración, fotogramas de eventos y observaciones manuales) va en un YAML por vídeo,
p. ej. ``configs/IMG_4660.yaml``.
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

Px = tuple[float, float]
Vec3 = tuple[float, float, float]


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --------------------------------------------------------------------------- pose
class PlayerCfg(_M):
    roi: tuple[float, float, float, float]  # ROI inicial (fracciones x0, y0, x1, y1)


class PoseCfg(_M):
    players: dict[str, PlayerCfg] = Field(default_factory=lambda: {
        "rojo": PlayerCfg(roi=(0.00, 0.05, 0.45, 1.00)),
        "negro": PlayerCfg(roi=(0.50, 0.05, 0.80, 0.75)),
    })
    static_image_mode: bool = True
    model_complexity: int = 1
    min_detection_confidence: float = 0.3
    roi_grow_w: float = 0.85  # semiancho de la nueva ROI = ancho de las articulaciones × este factor
    roi_grow_h: float = 0.75
    roi_min_half_w: float = 0.12
    roi_min_half_h: float = 0.25
    debug_video: bool = True
    debug_scale: int = 3


# --------------------------------------------------------------------------- calibración
TABLE_HALF_W, TABLE_HALF_L, TABLE_Y = 0.7625, 1.37, 0.76
NET_POST_X, NET_TOP_Y = 0.915, 0.9125


class CalibCfg(_M):
    reference_frame: int = 90
    # Pares imagen (px, resolución original) ↔ mundo (m, sistema de la mesa)
    image_points: list[Px]
    world_points: list[Vec3]
    focal_min: float = 1500.0
    focal_max: float = 6000.0
    focal_step: float = 50.0  # con 50 se reproduce exactamente la cámara del prototipo
    # Si se indica, se usa esta cámara (JSON con K, rvec, tvec) en lugar de calibrar
    camera_file: str | None = None


# --------------------------------------------------------------------------- registro
class RegisterCfg(_M):
    scale: float = 0.5
    orb_features: int = 6000
    ratio: float = 0.75
    min_matches: int = 30
    ransac_px: float = 4.0
    body_margin_px: float = 160.0  # margen alrededor de los jugadores (px a resolución original)
    static_masks: list[tuple[float, float, float, float]] = [(0.82, 0.55, 1.0, 1.0)]  # árbitro


# --------------------------------------------------------------------------- bola
class BallDetectCfg(_M):
    frames: tuple[int, int]  # rango de fotogramas a analizar
    scale: int = 2
    frame_gap: int = 2
    diff_threshold: int = 25
    v_min: int = 150
    s_max_white: int = 70
    h_max_orange: int = 25
    s_min_orange: int = 120
    area: tuple[int, int] = (6, 220)
    max_aspect: float = 3.2
    max_size: int = 30


class BallTrackCfg(_M):
    body_dist: float = 55.0
    head_dist: float = 90.0
    v_min: float = 4.0
    v_max: float = 260.0
    seed_max_acc: float = 8.0
    radius0: float = 14.0
    radius_k: float = 0.25
    min_len: int = 6


class PhysicsCfg(_M):
    g: float = 9.81
    drag_k: float = 0.14
    ball_radius: float = 0.02
    restitution: float = 0.88
    friction: float = 0.8
    substeps: int = 12


class PlacementCfg(_M):
    hip_jump: float = 0.08  # corte de seguimiento si la cadera salta más de esta fracción del ancho
    foot_smooth: int = 6
    joint_smooth: int = 2
    bat_offset: float = 0.17


# --------------------------------------------------------------------------- punto (manual, paso 1)
class TrackRef(_M):
    """Trayectoria 2D del tracker, identificada por su fotograma inicial."""
    start: int
    tolerance: int = 3  # si no existe exactamente, aceptar la más cercana a ± tolerance fotogramas


class EventsCfg(_M):
    toss: int
    serve: int
    bounce1: int
    bounce2: int
    ret: int
    bounce3: int
    third: int
    end: int


class ServeCfg(_M):
    contact_prior: Vec3
    contact_sigma: float = 0.35
    obs: dict[int, Px]
    bounce1_px: Px
    bounce2_px: Px
    over_net_track: TrackRef
    over_net_from: int
    to_receiver_obs: dict[int, Px]
    receiver_bat_sigma: float = 0.2  # el punto de golpe del resto, cerca de la pala estimada del que resta


class ReturnCfg(_M):
    track: TrackRef
    bat_sigma: float = 0.25  # el punto de golpe de la tercera bola, cerca de la pala estimada del que saca


class ThirdCfg(_M):
    track: TrackRef
    last_frame: int
    min_x_px: float
    extra_obs: dict[int, Px] = {}


class NetCfg(_M):
    """Toque de red: la bola se ancla en el plano Z = 0 (rayo del píxel ∩ plano de la red), como los botes en la
    mesa. El fotograma se elige entre la última observación antes de la red y la primera después."""
    tape_height: float = 0.915
    height_sigma: float = 0.03  # prior suave: el centro de la bola cerca de la cinta


class AfterNetCfg(_M):
    obs: dict[int, Px]
    v_guess: Vec3 = (-1.0, 1.0, 3.0)
    floor_y: float = 0.02


class TossCfg(_M):
    track: TrackRef


class PointCfg(_M):
    server: str
    receiver: str
    events: EventsCfg
    serve: ServeCfg
    ret: ReturnCfg
    third: ThirdCfg
    net: NetCfg = Field(default_factory=NetCfg)
    after_net: AfterNetCfg
    toss: TossCfg
    # continuidad suave en los golpes: σ (m) entre el punto donde llega la bola y donde sale
    hit_sigma: float = 0.05
    # los fotogramas de golpe manuales (ret, third) se buscan en ± este margen
    hit_frame_search: int = 4


# --------------------------------------------------------------------------- raíz
class Config(_M):
    pose: PoseCfg = Field(default_factory=PoseCfg)
    calibration: CalibCfg
    registration: RegisterCfg = Field(default_factory=RegisterCfg)
    ball_detect: BallDetectCfg
    ball_track: BallTrackCfg = Field(default_factory=BallTrackCfg)
    physics: PhysicsCfg = Field(default_factory=PhysicsCfg)
    placement: PlacementCfg = Field(default_factory=PlacementCfg)
    point: PointCfg


def load_config(path: str | Path) -> Config:
    path = Path(path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg = Config.model_validate(data)
    if cfg.calibration.camera_file and not Path(cfg.calibration.camera_file).is_absolute():
        cfg.calibration.camera_file = str((path.parent / cfg.calibration.camera_file).resolve())
    return cfg
