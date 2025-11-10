import os
import sys
import random
from typing import Optional

BASE_DIR = os.path.dirname(__file__)
sys.path.append(os.path.join(BASE_DIR, "two-player-games"))

from two_player_games.games.dots_and_boxes import (
    DotsAndBoxes,
    DotsAndBoxesState,
    DotsAndBoxesMove,
)
from two_player_games.player import Player

from solver import alpha_beta_search, SearchStats


# --- funkcja oceny ---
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


# --- funkcja pomocnicza do wczytywania liczby całkowitej ---
def choose_int(
    prompt: str,
    min_val: Optional[int] = None,
    max_val: Optional[int] = None,
) -> int:
    """
    Wczytuje liczbę całkowitą z walidacją zakresu.
    """
    while True:
        val = input(prompt)
        try:
            num = int(val)
        except ValueError:
            print(" Proszę podać liczbę całkowitą.")
            continue

        if min_val is not None and num < min_val:
            print(f" Wartość musi być ≥ {min_val}.")
            continue
        if max_val is not None and num > max_val:
            print(f" Wartość musi być ≤ {max_val}.")
            continue
        return num


# --- mapowanie poziomu trudności ---
def difficulty_to_params(level: int):
    """
    Mapowanie poziomu trudności -> (głębokość, max_moves_per_node).
    """
    if level == 1:
        # łatwy – mała głębokość i ograniczona liczba ruchów
        return 1, 5
    elif level == 2:
        # średni – większa głębokość, ale wciąż ograniczamy ruchy
        return 2, 10
    elif level == 3:
        # trudny – głębokość 3, bez ograniczenia ruchów
        return 3, None
    else:
        return 2, 10


# --- opis ruchu ---
def describe_move(move: DotsAndBoxesMove) -> str:
    """
    Ładny, tekstowy opis ruchu.

    UWAGA: w bibliotece współrzędne dla 'h' i 'v' są inne:

    - Dla linii poziomych ("h"):
        move.loc = (kol, wiersz)
      więc do opisu chcemy:
        wiersz = move.loc[1], kol = move.loc[0]

    - Dla linii pionowych ("v"):
        move.loc = (wiersz, kol)
      więc do opisu:
        wiersz = move.loc[0], kol = move.loc[1]
    """
    if move.connection == "h":
        col, row = move.loc  # (kol, wiersz)
        return f"H (wiersz={row}, kol={col}) – pozioma linia"
    else:
        row, col = move.loc  # (wiersz, kol)
        return f"V (wiersz={row}, kol={col}) – pionowa linia"


# --- główna funkcja gry człowieka z komputerem ---
def play_vs_ai():
    print("=== Szewc (La Pipopipette) – gra przeciwko komputerowi ===\n")

    # --- wybór rozmiaru planszy ---
    print("Rozmiar planszy Szewca to N x N pól (czyli N+1 punktów w każdym kierunku).")
    board_size = choose_int("Podaj N (np. 2, 3, 4) [domyślnie 3]: ", 1)
    if board_size <= 0:
        board_size = 3  # domyślna wartość

    # --- wybór poziomu trudności ---
    print("\nWybierz poziom trudności komputera:")
    print("  1 – łatwy   (płytkie przeszukiwanie, mało ruchów)")
    print("  2 – średni  (umiarkowana głębokość i liczba ruchów)")
    print("  3 – trudny  (pełne drzewo, głębokość 3)")
    level = choose_int("Poziom [1–3]: ", 1, 3)
    depth_ai, max_moves_per_node = difficulty_to_params(level)

    # --- inicjalizacja gry ---
    game = DotsAndBoxes(size=board_size)
    state: DotsAndBoxesState = game.state

    players = list(state.get_players())
    if len(players) != 2:
        raise RuntimeError("Gra Szewc powinna mieć dokładnie dwóch graczy.")

    p1, p2 = players

    # --- wybór, kim gra człowiek ---
    print("\nKto ma być człowiekiem?")
    print(f"  1 – gracz {p1.char}")
    print(f"  2 – gracz {p2.char}")
    human_choice = choose_int("Wybierz [1/2]: ", 1, 2)

    if human_choice == 1:
        human_player = p1
        ai_player = p2
    else:
        human_player = p2
        ai_player = p1

    print("\n=== START GRY ===")
    print(f"Plansza: {board_size} x {board_size}")
    print(f"Człowiek gra jako gracz {human_player.char}")
    print(f"Komputer gra jako gracz {ai_player.char} (poziom {level}, głębokość={depth_ai})\n")

    # Możesz ustawić False, jeśli chcesz, by komputer grał za każdym razem inaczej
    use_fixed_seed = True
    rng = random.Random(123) if use_fixed_seed else random

    # --- główna pętla gry ---
    while not state.is_finished():
        current_player = state.get_current_player()

        print("\nAktualny stan planszy:")
        print(state)
        print(f"Na ruchu: gracz {current_player.char}")

        moves = list(state.get_moves())
        if not moves:
            print("Brak możliwych ruchów – koniec gry.")
            break

        if current_player == human_player:
            # --- tura człowieka ---
            print("\nDostępne ruchy (indeksy od 0):")
            for i, m in enumerate(moves):
                opis = describe_move(m)
                print(f"  {i}: {opis}")

            print("\nUwaga: współrzędne odnoszą się do siatki linii, nie pól.")
            move_idx = choose_int(
                f"Wybierz numer ruchu [0..{len(moves)-1}]: ",
                0,
                len(moves) - 1,
            )
            chosen_move = moves[move_idx]
            print(f"Wybrałaś ruch: {describe_move(chosen_move)}")
            state = state.make_move(chosen_move)

        else:
            # --- tura komputera ---
            print("\nRuch komputera – myśli...")

            stats = SearchStats()
            best_move = alpha_beta_search(
                state=state,
                depth=depth_ai,
                eval_fn=dots_and_boxes_eval,
                root_player=ai_player,
                max_moves_per_node=max_moves_per_node,
                rng=rng,
                stats=stats,
            )

            print(f"Komputer wybiera ruch: {describe_move(best_move)}")
            print(f"(odwiedzonych węzłów w drzewie: {stats.nodes})")
            state = state.make_move(best_move)

    # --- koniec gry ---
    print("\n=== KONIEC GRY ===")
    print("Stan końcowy:")
    print(state)

    winner = state.get_winner()
    scores = state.get_scores()

    print("\nWyniki:")
    for p, s in scores.items():
        print(f"  Gracz {p.char}: {s}")

    if winner is None:
        print("\nRemis!")
    else:
        if winner == human_player:
            print(f"\n Wygrywasz jako gracz {winner.char}!")
        else:
            print(f"\n Komputer wygrywa jako gracz {winner.char}.")


def main():
    play_vs_ai()


if __name__ == "__main__":
    main()
