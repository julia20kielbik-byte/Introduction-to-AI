import math
import random
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Protocol, runtime_checkable


@runtime_checkable
class GameState(Protocol):
    """
    Ogólny interfejs stanu gry dwuosobowej deterministycznej.

    Zgodny z two_player_games.state.State:
      - get_moves() -> Iterable[Move]
      - get_current_player() -> Player
      - make_move(move) -> GameState (nowy obiekt, bez modyfikacji starego)
      - is_finished() -> bool
      - get_winner() -> Optional[Player]
      - get_players() -> Iterable[Player]
    """

    def get_moves(self) -> Iterable[Any]: ...
    def get_current_player(self) -> Any: ...
    def make_move(self, move: Any) -> "GameState": ...
    def is_finished(self) -> bool: ...
    def get_winner(self) -> Optional[Any]: ...
    def get_players(self) -> Iterable[Any]: ...


# Typ funkcji oceny: (stan, gracz-dla-którego-liczymy) -> liczba
EvalFn = Callable[[GameState, Any], float]


@dataclass
class SearchStats:
    nodes: int = 0  # ile stanów odwiedziliśmy

def alpha_beta_search(
    state: GameState,
    depth: int,
    eval_fn: EvalFn,
    root_player: Optional[Any] = None,
    max_moves_per_node: Optional[int] = None,
    rng: Optional[random.Random] = None,
    stats: Optional[SearchStats] = None,
) -> Any:
    """
    Minimax z obcinaniem alfa–beta.

    Zwraca najlepszy ruch z bieżącego stanu gry, losując
    równorzędny ruch jeśli jest kilka o tej samej wartości.

    Parametry:
        state: stan gry, od którego zaczynamy szukanie
        depth: maksymalna głębokość przeszukiwania (liczba pełnych poziomów)
        eval_fn: funkcja oceny (state, root_player) -> float
        root_player: gracz, z którego perspektywy liczymy wartość
                     (domyślnie aktualny gracz w podanym stanie)
        max_moves_per_node: jeśli != None, w każdym stanie analizujemy
                            losowo najwyżej tyle ruchów (wariant "dla chętnych")
        rng: źródło losowości (np. random.Random(123)); jeśli None, używane
             jest globalne random
        stats: obiekt SearchStats – jeśli podany, wpisujemy do niego liczbę
               odwiedzonych węzłów
    """

    if rng is None:
        rng = random
    if stats is None:
        stats = SearchStats()

    if root_player is None:
        root_player = state.get_current_player()

    def _alphabeta_value(
        s: GameState,
        d: int,
        alpha: float,
        beta: float,
    ) -> float:
        stats.nodes += 1

        # warunek stopu: koniec gry lub osiągnięta głębokość
        if d == 0 or s.is_finished():
            return eval_fn(s, root_player)

        current_player = s.get_current_player()
        moves = list(s.get_moves())

        if not moves:
            # brak legalnych ruchów
            return eval_fn(s, root_player)

        # ograniczenie liczby ruchów
        if max_moves_per_node is not None and len(moves) > max_moves_per_node:
            moves = rng.sample(moves, max_moves_per_node)

        maximizing = (current_player == root_player)

        if maximizing:
            value = -math.inf
            for move in moves:
                child = s.make_move(move)
                value = max(value, _alphabeta_value(child, d - 1, alpha, beta))
                alpha = max(alpha, value)
                if alpha >= beta:
                    break  # obcięcie beta
            return value
        else:
            value = math.inf
            for move in moves:
                child = s.make_move(move)
                value = min(value, _alphabeta_value(child, d - 1, alpha, beta))
                beta = min(beta, value)
                if alpha >= beta:
                    break  # obcięcie alfa
            return value

    # --- wybór najlepszego ruchu z poziomu korzenia ---

    current_player = state.get_current_player()
    moves = list(state.get_moves())
    if not moves:
        raise ValueError("Brak możliwych ruchów w stanie początkowym.")

    if max_moves_per_node is not None and len(moves) > max_moves_per_node:
        moves = rng.sample(moves, max_moves_per_node)

    maximizing = (current_player == root_player)

    best_value: Optional[float] = None
    best_moves: list[Any] = []

    alpha, beta = -math.inf, math.inf

    for move in moves:
        child = state.make_move(move)
        value = _alphabeta_value(child, depth - 1, alpha, beta)

        if best_value is None:
            best_value = value
            best_moves = [move]
        else:
            if (maximizing and value > best_value) or (not maximizing and value < best_value):
                best_value = value
                best_moves = [move]
            elif value == best_value:
                # ruch o tej samej jakości – dokładamy do listy
                best_moves.append(move)

        # aktualizacja alfa/beta na poziomie korzenia
        if maximizing:
            alpha = max(alpha, best_value)
        else:
            beta = min(beta, best_value)

        if alpha >= beta:
            break

    # Losujemy jeden z najlepszych ruchów
    return rng.choice(best_moves)
