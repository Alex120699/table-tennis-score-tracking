import numpy as np

from tt3d.ball.rally import RallyResult, trim_ends


def test_trim_ends_cuts_only_outside_play():
    """La cola que el ajuste no sigue (bola botando en el suelo) y la cabeza (bola en la mano) se quitan; lo de
    dentro del juego se queda aunque tenga error."""
    ev = [dict(f=20, kind="hit"), dict(f=40, kind="bounce"), dict(f=60, kind="hit")]
    obs = {f: (0.0, 0.0) for f in range(0, 100)}
    err = {f: 2.0 for f in obs}
    for f in range(80, 100):
        err[f] = 60.0  # tras el último evento, a partir del 80
    for f in range(0, 8):
        err[f] = 40.0  # antes del primero, hasta el 7
    err[30] = err[31] = err[32] = 50.0  # dentro del juego
    err[70] = 90.0  # un fallo suelto no corta
    out = trim_ends(RallyResult({}, ev, err), obs)
    assert min(out) == 8 and max(out) == 79
    assert all(f in out for f in (30, 31, 32, 70))


def test_event_between_frames_is_timed_to_a_fraction():
    """Un bote que cae a 0,4 fotogramas de su fotograma: con el instante fraccionario el ajuste lo encuentra y el
    error baja respecto a ponerlo en el fotograma entero."""
    from pathlib import Path

    from tt3d.ball.physics import Physics
    from tt3d.ball.rally import Event, fit_rally
    from tt3d.calib.table import calibrate
    from tt3d.config import PhysicsCfg, load_config

    cam, _ = calibrate(load_config(Path(__file__).resolve().parents[1] / "configs" / "IMG_4660.yaml").calibration,
                       3840, 2160)
    ph = Physics(PhysicsCfg(), 60.0)
    a, b, c = np.array([0.3, 1.0, -1.7]), np.array([-0.2, ph.top, 0.6]), np.array([-0.4, 1.05, 1.6])
    tau = 0.4  # el bote ocurre en 125,4
    obs = {}
    v = ph.shoot_t(a, b, 0.0, 25, tau)
    tr, _, _ = ph.flight(a, v, 0.0, 25, tau)
    for i, p in enumerate(tr):
        obs[100 + i] = cam.project(p)[0]
    v = ph.shoot_t(b, c, 1 - tau, 14, 0.0)
    tr, _, _ = ph.flight(b, v, 1 - tau, 14, 0.0)
    for i, p in enumerate(tr):
        obs[126 + i] = cam.project(p)[0]
    ev = [Event(100, "hit"), Event(125, "bounce"), Event(140, "hit")]
    whole = fit_rally(cam, ph, obs, ev, spin=None, subframe=None)
    frac = fit_rally(cam, ph, obs, ev, spin=None)
    assert abs(frac.events[1]["t"] - tau) < 0.1
    assert np.median(list(frac.px_err.values())) < 0.5 * np.median(list(whole.px_err.values()))
    assert np.linalg.norm(np.array(frac.events[1]["pos"]) - b) < 0.03
