import os
import sys
import time
from collections import Counter
from typing import Tuple, Optional

BASE_DIR = os.path.dirname(__file__)
sys.path.append(os.path.join(BASE_DIR, "two-player-games"))

from two_player_games.games.dots_and_boxes import DotsAndBoxes, DotsAndBoxesState
from two_player_games.player import Player
from solver import alpha_beta_search, SearchStats


# --- funkcja oceny dla Szewca ---
def dots_and_boxes_eval(state: DotsAndBoxesState, root_player: Player) -> float:
    """
    Ocena stanu dla gry Szewc:
    różnica liczby zdobytych pól (root_player - przeciwnik).
    """
    scores = state.get_scores()

    if root_player not in scores:
        return 0.0

    opponents = [p for p in scores.keys() if p != root_player]
    opponent = opponents[0] if opponents else root_player

    return float(scores[root_player] - scores[opponent])


# --- funkcja rozgrywająca jedną partię N vs M ---
def play_one_game(
    depth_p1: int,
    depth_p2: int,
    size: int = 2,
    max_moves_per_node: Optional[int] = None,
    limit_only_player1: bool = False,
    verbose: bool = False,
) -> Tuple[Optional[Player], dict]:
    """
    Rozgrywa jedną partię Szewca.

    Jeśli limit_only_player1 == True:
        - tylko gracz 1 ma ograniczenie max_moves_per_node,
        - gracz 2 przeszukuje pełne drzewo (bez ograniczenia).
    W przeciwnym razie:
        - obaj gracze korzystają z tego samego max_moves_per_node.
    """
    game = DotsAndBoxes(size=size)
    state: DotsAndBoxesState = game.state

    players = list(state.get_players())
    player1, player2 = players[0], players[1]

    depths = {player1: depth_p1, player2: depth_p2}

    if verbose:
        print("Stan początkowy:")
        print(state)
        print()

    while not state.is_finished():
        current_player = state.get_current_player()
        depth = depths[current_player]

        # --- ustalenie faktycznego limitu ruchów dla bieżącego gracza ---
        if limit_only_player1:
            if current_player is player1:
                effective_max_moves = max_moves_per_node
            else:
                effective_max_moves = None
        else:
            effective_max_moves = max_moves_per_node

        stats = SearchStats()
        best_move = alpha_beta_search(
            state=state,
            depth=depth,
            eval_fn=dots_and_boxes_eval,
            root_player=current_player,
            max_moves_per_node=effective_max_moves,
            stats=stats,
        )

        state = state.make_move(best_move)

        if verbose:
            print(
                f"Ruch gracza {current_player.char} (głębokość {depth}), "
                f"odwiedzonych węzłów: {stats.nodes}"
            )
            print(state)
            print()

    winner = state.get_winner()
    scores = state.get_scores()

    if verbose:
        print("Wyniki końcowe:")
        for p, s in scores.items():
            print(f"  Gracz {p.char}: {s}")
        if winner is None:
            print("Remis!")
        else:
            print(f"Wygrywa gracz {winner.char}")

    return winner, scores


# --- eksperyment podstawowy ---
def experiment():
    """
    Porównanie kilku par (N, M) na planszy 4x4.
    Wyniki będą się nieco różnić między uruchomieniami (losowość).
    """
    board_size = 4
    games_per_pair = 10
    depth_pairs = [(1, 1), (1, 2), (2, 3), (3, 3), (3, 2), (2, 4)]

    for depth_p1, depth_p2 in depth_pairs:
        print(
            f"\n=== Głębokość P1={depth_p1} vs P2={depth_p2} "
            f"(plansza {board_size}x{board_size}) ==="
        )

        results = Counter()

        for _ in range(games_per_pair):
            winner, _ = play_one_game(
                depth_p1=depth_p1,
                depth_p2=depth_p2,
                size=board_size,
                verbose=False,
            )
            if winner is None:
                results["draw"] += 1
            elif winner.char == "1":
                results["p1"] += 1
            else:
                results["p2"] += 1

        print(f"Wyniki po {games_per_pair} grach:")
        print(f"  P1 (głębokość {depth_p1}): {results['p1']}")
        print(f"  P2 (głębokość {depth_p2}): {results['p2']}")
        print(f"  Remisy: {results['draw']}")


# --- zadania dodatkowe (dla chętnych) ---
def extra_experiments():
    """
    Analiza wpływu ograniczenia liczby ruchów w węźle:
      - porównanie gier BEZ ograniczenia,
      - oraz gier z ograniczeniem tylko dla gracza 1.
    Plansza 4x4, ta sama głębokość dla obu graczy.
    """
    print("\n=== [ZADANIE DODATKOWE 1] Wpływ max_moves_per_node (tylko P1) ===")

    board_size = 4
    depth = 3
    games_per_case = 20

    # None = przypadek bazowy (bez ograniczenia, obaj gracze)
    max_moves_options = [None, 2, 5, 10, 15, 20]

    for max_moves in max_moves_options:
        if max_moves is None:
            label = "BEZ ograniczenia"
            limit_only_p1 = False
        else:
            label = f"OGRANICZENIE {max_moves} ruchów (gracz 1)"
            limit_only_p1 = True

        results = Counter()
        total_time = 0.0

        print(f"\n{label}")
        print(f"Plansza {board_size}x{board_size}, głębokość={depth}")

        for _ in range(games_per_case):
            t0 = time.perf_counter()
            winner, _ = play_one_game(
                depth_p1=depth,
                depth_p2=depth,
                size=board_size,
                max_moves_per_node=max_moves,
                limit_only_player1=limit_only_p1,
                verbose=False,
            )
            total_time += time.perf_counter() - t0

            if winner is None:
                results["draw"] += 1
            elif winner.char == "1":
                results["p1"] += 1
            else:
                results["p2"] += 1

        avg_time = total_time / games_per_case
        print(
            f"Wyniki po {games_per_case} grach:"
            f"  P1={results['p1']:2}, P2={results['p2']:2}, "
            f"Remis={results['draw']:2}, "
            f"Śr.czas partii={avg_time:.3f}s"
        )


# --- główny punkt wejścia ---
def main():
    print("Jedna przykładowa gra (głębokość 2 vs 2):")
    play_one_game(depth_p1=2, depth_p2=2, size=3, verbose=True)

    print("\n--- EKSPERYMENTY PODSTAWOWE ---")
    experiment()

    print("\n--- EKSPERYMENTY DODATKOWE ---")
    extra_experiments()


if __name__ == "__main__":
    main()
