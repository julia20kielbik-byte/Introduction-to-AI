from solver import (
    ackley_1d,
    ackley_1d_grad,
    ackley_2d,
    ackley_2d_grad,
    multi_start_gd,
    multi_start_gd_momentum
)

from plots import (
    plot_ackley_1d_with_trajectories,
    plot_ackley_2d_with_trajectories,
)


def experiment_1d():
    alphas = [0.0005, 0.001, 0.005, 0.01, 0.04, 0.05, 0.1]

    print("------------ 1D Ackley gradient zwykły (20 restartów) -----------")
    for a in alphas:
        xmin, fmin, hist = multi_start_gd(
            ackley_1d,
            ackley_1d_grad,
            alpha=a,
            restarts=20,
            dim=1
        )

        xmin_val = xmin.item()
        fmin_val = fmin.item()

        print(
            f"alpha={a:0.4f} -> "
            f"xmin={xmin_val:.6f},  f(xmin)={fmin_val:.6f},  "
            f"iters={len(hist) - 1}"
        )

    print("\n--------- 1D Ackley gradient z momentum (20 restartów) ---------")
    for a in alphas:
        xmin, fmin, hist = multi_start_gd_momentum(
            ackley_1d,
            ackley_1d_grad,
            alpha=a,
            beta=0.9,
            restarts=20,
            dim=1
        )

        xmin_val = xmin.item()
        fmin_val = fmin.item()

        print(
            f"[momentum] alpha={a:0.4f} -> "
            f"xmin={xmin_val:.6f},  f(xmin)={fmin_val:.6f},  "
            f"iters={len(hist) - 1}"
        )


def experiment_2d():
    alphas = [0.0005, 0.001, 0.005, 0.01, 0.05, 0.08, 0.1]

    print("\n----------- 2D Ackley gradient zwykły (20 restartów) -----------")
    for a in alphas:
        xmin, fmin, hist = multi_start_gd(
            ackley_2d,
            ackley_2d_grad,
            alpha=a,
            restarts=20,
            dim=2
        )

        fmin_val = fmin.item()

        print(
            f"alpha={a:0.4f} -> "
            f"xmin={xmin},  f(xmin)={fmin_val:.6f},  "
            f"iters={len(hist) - 1}"
        )

    print("\n---------- 2D Ackley gradient z momentum (20 restartów) ---------")
    for a in alphas:
        xmin, fmin, hist = multi_start_gd_momentum(
            ackley_2d,
            ackley_2d_grad,
            alpha=a,
            beta=0.9,
            restarts=20,
            dim=2
        )

        fmin_val = fmin.item()

        print(
            f"[momentum] alpha={a:0.4f} -> "
            f"xmin={xmin},  f(xmin)={fmin_val:.6f},  "
            f"iters={len(hist) - 1}"
        )


if __name__ == "__main__":
    experiment_1d()
    experiment_2d()

    alpha_plot = 0.05

    print(f"\nRysuję wykres 1D dla alpha = {alpha_plot}")
    plot_ackley_1d_with_trajectories(alpha_gd=alpha_plot, alpha_mom=alpha_plot)

    print(f"\nRysuję wykres 2D dla alpha = {alpha_plot}")
    plot_ackley_2d_with_trajectories(alpha_gd=alpha_plot, alpha_mom=alpha_plot)
