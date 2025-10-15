import numpy as np
import matplotlib.pyplot as plt

from solver import GeneticAlgorithm, genome_to_control, calc_path, calc_target


def trivial_solution(time_steps=200) -> np.ndarray:
    return np.zeros(2 * time_steps, dtype=np.uint8)


def random_solution(time_steps=200, max_ones=300, seed=123) -> np.ndarray:
    rng = np.random.default_rng(seed)
    g = rng.integers(0, 2, size=2 * time_steps, dtype=np.uint8)
    ones = np.flatnonzero(g == 1)
    excess = ones.size - max_ones
    if excess > 0:
        g[rng.choice(ones, size=excess, replace=False)] = 0
    return g


def evaluate_and_print(label: str, genome: np.ndarray):
    fit = float(calc_target(genome))
    print(f"{label:>20}: fitness = {fit:.3f},  sum(1) = {genome.sum()}")


def plot_history(history):
    gens = np.arange(1, history["best"].size + 1)
    plt.figure()
    plt.plot(gens, history["best"], label="best")
    plt.plot(gens, history["mean"], label="mean")
    plt.fill_between(gens,
                     history["mean"] - history["std"],
                     history["mean"] + history["std"],
                     alpha=0.2, label="mean ± std")
    plt.xlabel("Generation")
    plt.ylabel("Fitness (maximize)")
    plt.title("GA progress")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_trajectory(genome, time_steps=200, dt=0.1):
    control = genome_to_control(genome, time_steps)
    pathx, pathz = calc_path(control, time=time_steps, dt=dt)
    x = np.array(pathx).squeeze()
    z = np.array(pathz).squeeze()

    plt.figure()
    plt.plot(x, z)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xlabel("x [m]")
    plt.ylabel("z [m]")
    plt.title("Final trajectory")
    plt.tight_layout()
    plt.show()


def main():
    # ===== Hiperparametry =====
    time_steps = 200
    population = 250
    generations = 100
    crossover_r = 0.6
    mutation_r = 0.01
    max_ones = 300
    seed = 42

    # ===== Baselines =====
    g_triv = trivial_solution(time_steps)
    g_rand = random_solution(time_steps, max_ones, seed)

    print("== Baselines ==")
    evaluate_and_print("trivial (all zeros)", g_triv)
    evaluate_and_print("random (constrained)", g_rand)

    # ===== GA =====
    ga = GeneticAlgorithm(
        time_steps=time_steps,
        population_size=population,
        generations=generations,
        crossover_rate=crossover_r,
        mutation_rate=mutation_r,
        max_ones=max_ones,
        seed=seed,
    )

    print("\n== GA hyperparameters ==")
    print(ga.get_parameters())

    best_genome, best_fitness, history = ga.solve(x0=None)

    print("\n== GA Result ==")
    print(f"Best fitness: {best_fitness:.3f}")
    print(f"Sum of ones in best: {best_genome.sum()}")

    # ===== Wykresy =====
    plot_history(history)
    plot_trajectory(best_genome, time_steps=time_steps, dt=0.1)

    # Dodatkowe: odległość końcowa i błąd
    final_x = float(np.array(calc_path(best_genome.reshape(time_steps, 2), time=time_steps, dt=0.1)[0][-1]))
    err = final_x - 350.0
    print(f"\nLanding distance x ≈ {final_x:.2f} m (target 350 m), error {err:.2f} m")


if __name__ == "__main__":
    main()
