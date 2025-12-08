import numpy as np
import matplotlib.pyplot as plt

from solver import (
    ackley_1d,
    ackley_1d_grad,
    ackley_2d,
    ackley_2d_grad,
    multi_start_gd,
    multi_start_gd_momentum
)


def plot_ackley_1d_with_trajectories(alpha_gd=0.04, alpha_mom=0.01):
    x = np.linspace(-5, 5, 1500)
    y = ackley_1d(x)

    xmin_gd, fmin_gd, hist_gd = multi_start_gd(
        ackley_1d,
        ackley_1d_grad,
        alpha=alpha_gd,
        restarts=20,
        dim=1
    )

    xmin_mom, fmin_mom, hist_mom = multi_start_gd_momentum(
        ackley_1d,
        ackley_1d_grad,
        alpha=alpha_mom,
        beta=0.9,
        restarts=10,
        dim=1
    )

    plt.figure(figsize=(8, 4))
    plt.plot(x, y, label="f(x)")

    xs_gd = hist_gd.flatten()
    plt.scatter(xs_gd, ackley_1d(xs_gd), s=25, color='red', label="Gradient Descent")

    xs_mom = hist_mom.flatten()
    plt.scatter(xs_mom, ackley_1d(xs_mom), s=25, color='green', marker="x", label="Momentum")

    plt.xlabel("x")
    plt.ylabel("f(x)")
    plt.title("Ackley 1D – najlepsze trajektorie (20 restartów)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_ackley_2d_with_trajectories(alpha_gd=0.08, alpha_mom=0.01):
    x = np.linspace(-5, 5, 400)
    y = np.linspace(-5, 5, 400)
    X, Y = np.meshgrid(x, y)

    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = ackley_2d(np.array([X[i, j], Y[i, j]]))

    xmin_gd, fmin_gd, hist_gd = multi_start_gd(
        ackley_2d,
        ackley_2d_grad,
        alpha=alpha_gd,
        restarts=10,
        dim=2
    )

    xmin_mom, fmin_mom, hist_mom = multi_start_gd_momentum(
        ackley_2d,
        ackley_2d_grad,
        alpha=alpha_mom,
        beta=0.9,
        restarts=20,
        dim=2
    )

    plt.figure(figsize=(6, 6))
    cf = plt.contourf(X, Y, Z, levels=60)
    plt.contour(X, Y, Z, colors='white', linewidths=0.4, levels=20)
    plt.colorbar(cf, label="f(x, y)")

    plt.plot(hist_gd[:, 0], hist_gd[:, 1], 'x--', color='red', label="Gradient Descent")
    plt.plot(hist_mom[:, 0], hist_mom[:, 1], 'x--', color='yellow', label="Momentum")

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Ackley 2D – najlepsze trajektorie (20 restartów)")
    plt.legend()
    plt.grid(False)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_ackley_1d_with_trajectories()
    plot_ackley_2d_with_trajectories()
