import numpy as np

#1D

def ackley_1d(x: float | np.ndarray) -> float | np.ndarray:
    x = np.asarray(x)
    term1 = -20 * np.exp(-0.2 * np.sqrt(x**2))
    term2 = -np.exp(np.cos(2 * np.pi * x))
    return term1 + term2 + 20 + np.e


def ackley_1d_grad(x: float | np.ndarray) -> float | np.ndarray:
    x = np.asarray(x, dtype=float)
    abs_x = np.abs(x)
    sign_x = np.sign(x)

    term1_grad = 4.0 * np.exp(-0.2 * abs_x) * sign_x
    term2_grad = 2.0 * np.pi * np.exp(np.cos(2.0 * np.pi * x)) * np.sin(2.0 * np.pi * x)
    return term1_grad + term2_grad

#2D

def ackley_2d(xy: np.ndarray) -> float:
    x, y = xy[0], xy[1]
    r = np.sqrt((x**2 + y**2) / 2.0)
    g = (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y)) / 2.0

    term1 = -20.0 * np.exp(-0.2 * r)
    term2 = -np.exp(g)
    return term1 + term2 + 20.0 + np.e


def ackley_2d_grad(xy: np.ndarray) -> np.ndarray:
    x, y = float(xy[0]), float(xy[1])
    r = np.sqrt((x**2 + y**2) / 2.0)
    g = (np.cos(2 * np.pi * x) + np.cos(2 * np.pi * y)) / 2.0

    if r == 0:
        term1_x = 0.0
        term1_y = 0.0
    else:
        common = np.exp(-0.2 * r) / r
        term1_x = 2.0 * x * common
        term1_y = 2.0 * y * common

    term2_x = np.pi * np.exp(g) * np.sin(2.0 * np.pi * x)
    term2_y = np.pi * np.exp(g) * np.sin(2.0 * np.pi * y)

    return np.array([term1_x + term2_x, term1_y + term2_y])

def gradient_descent(
    f,
    grad_f,
    x0,
    alpha: float,
    max_iters: int = 1000,
    tol: float = 1e-6
):
    x = np.array(x0, dtype=float)
    history = [x.copy()]

    for k in range(max_iters):
        g = grad_f(x)
        step = alpha * g
        x_new = x - step

        history.append(x_new.copy())

        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            break
        x = x_new

    return x, f(x), np.array(history)
