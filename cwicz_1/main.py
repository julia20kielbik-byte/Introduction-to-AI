import numpy as np
import matplotlib.pyplot as plt

from solver import GeneticAlgorithm, calc_path, calc_target


# ====== Baseline solutions ======

def trivial_solution_zeros(time_steps: int = 200) -> np.ndarray:
    """Wszystkie zera."""
    return np.zeros(2 * time_steps, dtype=np.uint8)


def trivial_solution_ones(time_steps: int = 200) -> np.ndarray:
    """Wszystkie jedynki."""
    return np.ones(2 * time_steps, dtype=np.uint8)


def random_solution(time_steps: int = 200, max_ones: int = 300) -> np.ndarray:
    rng = np.random.default_rng()
    g = rng.integers(0, 2, size=2 * time_steps, dtype=np.uint8)
    ones = np.flatnonzero(g == 1)
    excess = ones.size - max_ones
    if excess > 0:
        g[rng.choice(ones, size=excess, replace=False)] = 0
    return g


def evaluate_and_print(label: str, genome: np.ndarray):
    fit = float(calc_target(genome))
    print(f"{label:>22}: fitness = {fit:.3f},  sum(1) = {int(genome.sum())}")


# ====== Wizualizacje ======

def plot_history(history):
    gens = np.arange(1, history["best"].size + 1)
    plt.figure()
    plt.plot(gens, history["best"], label="best")
    plt.plot(gens, history["mean"], label="mean")
    plt.fill_between(
        gens,
        history["mean"] - history["std"],
        history["mean"] + history["std"],
        alpha=0.2,
        label="mean ± std",
    )
    plt.xlabel("Generation")
    plt.ylabel("Fitness (maximize)")
    plt.title("GA progress")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_single_trajectory(genome: np.ndarray, label: str, color: str,
                           time_steps: int = 200, dt: float = 0.1, target_x: float = 350.0):
    pathx, pathz = calc_path(genome, time=time_steps, dt=dt)
    x = np.array(pathx).squeeze()
    z = np.array(pathz).squeeze()

    final_x = float(x[-1])
    final_z = float(z[-1])
    distance_error = target_x - final_x
    abs_error = abs(distance_error)

    # --- konsola ---
    print(f"{label:>22}: final_x = {final_x:.2f} m, final_z = {final_z:.2f} m, "
          f"distance to target = {distance_error:+.2f} m")

    # --- wykres ---
    plt.figure()
    plt.plot(x, z, color=color, linewidth=2, marker='', markersize=4, label=label)
    plt.axhline(0, linestyle="--", linewidth=1, color="gray")
    plt.axvline(target_x, linestyle=":", color="black", linewidth=1, label="target 350 m")
    plt.xlabel("x [m]")
    plt.ylabel("z [m]")
    plt.title(f"{label}\nFinal x = {final_x:.2f} m, distance to target = {abs_error:.2f} m")
    plt.legend()
    plt.tight_layout()
    plt.show()


# ====== Główny program ======

def main():
    # --- Hiperparametry ---
    time_steps = 200
    population = 250
    generations = 100
    crossover_r = 0.6
    mutation_r = 0.001
    max_ones = 300
    target_x = 350.0

    # --- Rozwiązania bazowe ---
    g_zeros = trivial_solution_zeros(time_steps)
    g_ones = trivial_solution_ones(time_steps)
    g_rand = random_solution(time_steps, max_ones)

    print("== Baselines ==")
    evaluate_and_print("Trivial (all zeros)", g_zeros)
    evaluate_and_print("Trivial (all ones)", g_ones)
    evaluate_and_print("Random", g_rand)

    # --- Wykresy baseline’ów (każdy osobno) ---
    plot_single_trajectory(g_zeros, "Trivial (all zeros)", "blue", time_steps, 0.1, target_x)
    plot_single_trajectory(g_ones, "Trivial (all ones)", "red", time_steps, 0.1, target_x)
    plot_single_trajectory(g_rand, "Random", "green", time_steps, 0.1, target_x)

    # --- Algorytm genetyczny ---
    ga = GeneticAlgorithm(
        time_steps=time_steps,
        population_size=population,
        generations=generations,
        crossover_rate=crossover_r,
        mutation_rate=mutation_r,
        max_ones=max_ones,
    )

    print("\n== GA hyperparameters ==")
    print(ga.get_parameters())

    best_genome, best_fitness, history = ga.solve(x0=None)

    print("\n== GA Result ==")
    print(f"Best fitness: {best_fitness:.3f}")
    print(f"Sum of ones in best: {int(best_genome.sum())}")
    best_objective = float(calc_target(best_genome))
    print(f"Objective (calc_target) for best: {best_objective:.3f}")

    # --- Historia fitness ---
    plot_history(history)

    # --- Trajektoria najlepszego rozwiązania GA ---
    plot_single_trajectory(best_genome, "GA best solution", "purple",
                           time_steps=time_steps, dt=0.1, target_x=target_x)


if __name__ == "__main__":
    main()
