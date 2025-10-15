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


def one_point_crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
    """Krzyżowanie jednopunktowe dwóch binarnych genomów."""
    assert a.shape == b.shape and a.ndim == 1
    n = a.shape[0]
    if n <= 1:
        return a.copy(), b.copy()
    point = rng.integers(1, n)  # punkt w [1, n-1]
    c1 = np.concatenate([a[:point], b[point:]])
    c2 = np.concatenate([b[:point], a[point:]])
    return c1, c2


def bitflip_mutation(genome: np.ndarray, p_m: float, rng: np.random.Generator) -> np.ndarray:
    """Mutacja bitowa z prawdopodobieństwem p_m na bit."""
    mask = rng.random(genome.shape, dtype=np.float64) < p_m
    return np.bitwise_xor(genome, mask.astype(np.uint8))


def enforce_max_ones(genome: np.ndarray, max_ones: int, rng: np.random.Generator) -> np.ndarray:
    """
    Twardy ogranicznik: suma bitów <= max_ones.
    Jeśli przekroczone, losowo wyzeruj nadmiarowe jedynki.
    """
    ones = np.flatnonzero(genome == 1)
    excess = ones.size - max_ones
    if excess > 0:
        to_zero = rng.choice(ones, size=excess, replace=False)
        genome[to_zero] = 0
    return genome


def roulette_wheel_selection(fitness: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """
    Selekcja ruletkowa. Dla stabilności przesuwamy do dodatnich wag:
    w_i = (f_i - f_min) + eps.
    Zwraca indeksy wybranych rodziców (z powtórzeniami).
    """
    f = fitness.astype(np.float64)
    f_min = f.min()
    weights = (f - f_min) + 1e-12
    prob = weights / weights.sum()
    return rng.choice(len(f), size=size, replace=True, p=prob)
