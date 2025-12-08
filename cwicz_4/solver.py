import numpy as np

# 1D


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

# 2D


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
    max_iters: int = 10000,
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


def gradient_descent_momentum(
    f,
    grad_f,
    x0,
    alpha: float,
    beta: float = 0.9,
    max_iters: int = 10000,
    tol: float = 1e-6
):
    x = np.array(x0, dtype=float)
    v = np.zeros_like(x)
    history = [x.copy()]

    for k in range(max_iters):
        g = grad_f(x)
        v = beta * v + alpha * g
        x_new = x - v
        history.append(x_new.copy())

        if np.linalg.norm(x_new - x) < tol:
            x = x_new
            break
        x = x_new

    return x, f(x), np.array(history)


def multi_start_gd(
    f,
    grad_f,
    alpha: float,
    restarts: int = 20,
    max_iters: int = 10000,
    low: float = -5,
    high: float = 5,
    dim: int = 1
):
    best_x = None
    best_val = np.inf
    best_hist = None

    for _ in range(restarts):
        x0 = np.random.uniform(low, high, size=dim)
        xmin, fmin, hist = gradient_descent(
            f, grad_f, x0, alpha=alpha, max_iters=max_iters
        )

        if fmin < best_val:
            best_val = fmin
            best_x = xmin
            best_hist = hist

    return best_x, best_val, best_hist


def multi_start_gd_momentum(
    f,
    grad_f,
    alpha: float,
    beta: float = 0.9,
    restarts: int = 20,
    max_iters: int = 10000,
    low: float = -5,
    high: float = 5,
    dim: int = 1
):
    best_x = None
    best_val = np.inf
    best_hist = None

    for _ in range(restarts):
        x0 = np.random.uniform(low, high, size=dim)
        xmin, fmin, hist = gradient_descent_momentum(
            f, grad_f, x0, alpha=alpha, beta=beta, max_iters=max_iters
        )

        if fmin < best_val:
            best_val = fmin
            best_x = xmin
            best_hist = hist

    return best_x, best_val, best_hist
