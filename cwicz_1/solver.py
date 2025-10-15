from typing import Dict, Tuple, Optional
import numpy as np


# ===== Fizyczny model i funkcja celu ======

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


# ===== Funkcje genetyczne ======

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


# ===== Algorytm genetyczny ======

class GeneticAlgorithm:
    """
    Sukcesja generacyjna.
    Reprezentacja: binarny genom długości 2*time_steps (dla każdego kroku: [cx, cz]).
    """

    def __init__(
        self,
        time_steps: int = 200,
        population_size: int = 200,
        generations: int = 200,
        crossover_rate: float = 0.9,
        mutation_rate: float = 0.002,
        max_ones: int = 300,
        seed: Optional[int] = None,
    ):
        self.time_steps = int(time_steps)
        self.genome_length = 2 * int(time_steps)
        self.population_size = int(population_size)
        self.generations = int(generations)
        self.crossover_rate = float(crossover_rate)
        self.mutation_rate = float(mutation_rate)
        self.max_ones = int(max_ones)
        self.rng = np.random.default_rng(seed)

    def get_parameters(self) -> Dict:
        return {
            "time_steps": self.time_steps,
            "genome_length": self.genome_length,
            "population_size": self.population_size,
            "generations": self.generations,
            "crossover_rate": self.crossover_rate,
            "mutation_rate": self.mutation_rate,
            "max_ones": self.max_ones,
        }

    def _evaluate(self, pop: np.ndarray) -> np.ndarray:
        return calc_target(pop.astype(float))

    def _init_population(self) -> np.ndarray:
        pop = self.rng.integers(0, 2, size=(self.population_size, self.genome_length), dtype=np.uint8)
        for i in range(self.population_size):
            pop[i] = enforce_max_ones(pop[i], self.max_ones, self.rng)
        return pop

    def solve(self, x0: Optional[np.ndarray] = None):
        """
        Zwraca:
          best_genome: np.ndarray (L,)
          best_fitness: float
          history: dict z przebiegiem ('best','mean','std','best_genome')
        """
        if x0 is not None:
            x0 = x0.astype(np.uint8).ravel()
            assert x0.size == self.genome_length
            x0 = enforce_max_ones(x0, self.max_ones, self.rng)
            rest = self._init_population()[1:]
            pop = np.vstack([x0, rest])
        else:
            pop = self._init_population()

        fitness = self._evaluate(pop)
        best_idx = int(np.argmax(fitness))
        best_genome = pop[best_idx].copy()
        best_fitness = float(fitness[best_idx])

        hist_best, hist_mean, hist_std = [], [], []

        for _ in range(self.generations):
            # Selekcja ruletkowa rodziców
            parent_ids = roulette_wheel_selection(fitness, self.rng, size=self.population_size)
            parents = pop[parent_ids]

            # Tworzenie nowej populacji (parujemy losowo)
            new_pop = []
            perm = self.rng.permutation(parents.shape[0])
            for i in range(0, parents.shape[0], 2):
                if i + 1 >= parents.shape[0]:
                    c = bitflip_mutation(parents[perm[i]].copy(), self.mutation_rate, self.rng)
                    c = enforce_max_ones(c, self.max_ones, self.rng)
                    new_pop.append(c)
                    break

                p1, p2 = parents[perm[i]], parents[perm[i + 1]]
                if self.rng.random() < self.crossover_rate:
                    c1, c2 = one_point_crossover(p1, p2, self.rng)
                else:
                    c1, c2 = p1.copy(), p2.copy()

                c1 = bitflip_mutation(c1, self.mutation_rate, self.rng)
                c2 = bitflip_mutation(c2, self.mutation_rate, self.rng)
                c1 = enforce_max_ones(c1, self.max_ones, self.rng)
                c2 = enforce_max_ones(c2, self.max_ones, self.rng)
                new_pop.extend([c1, c2])

            # Czysta sukcesja generacyjna
            pop = np.array(new_pop, dtype=np.uint8)[: self.population_size]

            # Ewaluacja i statystyki
            fitness = self._evaluate(pop)
            gen_best = float(fitness.max())
            gen_mean = float(fitness.mean())
            gen_std = float(fitness.std())

            hist_best.append(gen_best)
            hist_mean.append(gen_mean)
            hist_std.append(gen_std)

            if gen_best > best_fitness:
                best_fitness = gen_best
                best_genome = pop[int(np.argmax(fitness))].copy()

        history = {
            "best": np.array(hist_best),
            "mean": np.array(hist_mean),
            "std": np.array(hist_std),
            "best_genome": best_genome.copy(),
        }
        return best_genome, best_fitness, history


def genome_to_control(genome: np.ndarray, time_steps: int = 200) -> np.ndarray:
    """Zamiana genomu (L=2*time_steps) na kontrolę (time_steps, 2) typu float."""
    return genome.astype(float).reshape(time_steps, 2)
