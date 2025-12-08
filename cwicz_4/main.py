import numpy as np
from solver import (
    ackley_1d,
    ackley_1d_grad,
    ackley_2d,
    ackley_2d_grad,
    gradient_descent,
)


def experiment_1d():
    alphas = [0.0005, 0.001, 0.01, 0.05, 0.1]
    x0 = 2.0

    print("------------ 1D Ackley gradient zwykły -----------")
    for a in alphas:
        xmin, fmin, hist = gradient_descent(ackley_1d, ackley_1d_grad, x0, alpha=a)
        print(f"alpha={a:0.4f} -> xmin={xmin:.6f}, f(xmin)={fmin:.6f}, iters={len(hist)-1}")

def experiment_2d():
    alphas = [0.0005, 0.001, 0.005, 0.01]
    x0_2d = np.array([2.0, 2.0])

    print("\n----------- 2D Ackley gradient zwykły -----------")
    for a in alphas:
        xmin, fmin, hist = gradient_descent(ackley_2d, ackley_2d_grad, x0_2d, alpha=a)
        print(f"alpha={a:0.4f} -> xmin={xmin}, f(xmin)={fmin:.6f}, iters={len(hist)-1}")

if __name__ == "__main__":
    experiment_1d()
    experiment_2d()
