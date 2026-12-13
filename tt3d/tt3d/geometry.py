"""Cámara calibrada: proyección y rayos en el sistema de la mesa."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np


class Camera:
    def __init__(self, K, rvec, tvec):
        self.K = np.asarray(K, float)
        self.rvec = np.asarray(rvec, float).reshape(3)
        self.tvec = np.asarray(tvec, float).reshape(3)
        self.R, _ = cv2.Rodrigues(self.rvec)
        self.center = (-self.R.T @ self.tvec).ravel()
        self._Kinv = np.linalg.inv(self.K)

    @property
    def focal(self) -> float:
        return float(self.K[0, 0])

    def project(self, X) -> np.ndarray:
        """Proyección pinhole sin distorsión (equivale a cv2.projectPoints con distCoeffs=None, pero sin el
        sobrecoste de llamada, que domina en los ajustes con miles de evaluaciones)."""
        X = np.atleast_2d(np.asarray(X, float))
        Xc = X @ self.R.T + self.tvec
        uv = Xc[:, :2] / Xc[:, 2:3]
        return uv * self.K[[0, 1], [0, 1]] + self.K[:2, 2]

    def ray(self, u: float, v: float) -> np.ndarray:
        """Dirección unitaria (sistema mesa) del rayo que pasa por el píxel (u, v)."""
        d = self.R.T @ self._Kinv @ np.array([u, v, 1.0])
        return d / np.linalg.norm(d)

    def on_plane(self, u: float, v: float, y: float) -> np.ndarray:
        """Intersección del rayo del píxel con el plano horizontal de altura y."""
        d = self.ray(u, v)
        return self.center + (y - self.center[1]) / d[1] * d

    # ------------------------------------------------------------------ IO
    def to_dict(self) -> dict:
        return dict(K=self.K.tolist(), rvec=self.rvec.tolist(), tvec=self.tvec.tolist())

    @classmethod
    def from_dict(cls, d: dict) -> "Camera":
        return cls(d["K"], d["rvec"], d["tvec"])

    @classmethod
    def load(cls, path: str | Path) -> "Camera":
        return cls.from_dict(json.loads(Path(path).read_text()))
