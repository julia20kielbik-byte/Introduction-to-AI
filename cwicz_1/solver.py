from typing import Dict, Tuple, Optional
import numpy as np

def calc_path(control: np.ndarray, time: int = 200, dt: float = 0.1):

    
    control = control.reshape(*control.shape[:-1], time, 2)
    posx = np.zeros(control.shape[:-2])
    posz = np.zeros(control.shape[:-2])
    velx = np.zeros(control.shape[:-2])
    velz = np.zeros(control.shape[:-2])

    pathx = [posx.copy()]
    pathz = [posz.copy()]

    t = 0
    while (posz >= 0).any():
        if t < time:
            cx = control[..., t, 0]
            cz = control[..., t, 1]
        else:
            cx = 0.0
            cz = 0.0

        velx = velx + (cx * 15.0 - 0.5 * velx) * dt
        velz = velz + (cz * 15.0 - 9.8 - 0.5 * velz) * dt

        alive = (posz >= 0)
        velx = velx * alive
        velz = velz * alive

        posx = posx + velx * dt
        posz = posz + velz * dt

        pathx.append(posx.copy())
        pathz.append(posz.copy())
        t += 1

    return pathx, pathz


def calc_target(control: np.ndarray):
    """
    Funkcja celu do maksymalizacji.
    Cel: wylądować jak najbliżej x=350. Im bliżej, tym lepiej (0 to optimum).
    """
    pathx, _ = calc_path(control)
    return -(pathx[-1] - 350.0) ** 2

