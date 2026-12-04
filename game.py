import subprocess
import argparse
import time
from pathlib import Path


WINNING_LINES = [
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
    (0, 4, 8),
    (2, 4, 6),
]


def check_winner(board):
    for a, b, c in WINNING_LINES:
        if board[a] != ".":
            if board[a] == board[b] == board[c]:
                return board[a]

    if "." not in board:
        return "Draw"

    return None


def print_board(board):
    print()
    print(" +---+---+---+")

    for row in range(3):
        values = board[row * 3:(row + 1) * 3]
        print(" | " + " | ".join(values) + " |")
        print(" +---+---+---+")

    print()


def gpu_move(player, device, board):
    result = subprocess.run(
        [
            "./competitor.exe",
            player,
            str(device),
            "".join(board),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    print(result.stdout, end="")

    for line in result.stdout.splitlines():
        if line.startswith("MOVE:"):
            return int(line.split(":")[1].strip())

    raise RuntimeError("GPU returned no move")


def play_game(delay, starting_player):
    result = subprocess.check_output(
        ["./competitor.exe", "--devices"],
        text=True
    )

    gpu_count = int(result.strip())

    if gpu_count == 0:
        raise RuntimeError("No CUDA GPU detected")

    devices = {
        "X": 0,
        "O": 1 if gpu_count >= 2 else 0,
    }

    print("=" * 55)
    print("COMPETING GPUs: CUDA TIC-TAC-TOE")
    print("=" * 55)

    print(f"Physical GPUs available: {gpu_count}")
    print(f"Player X device: {devices['X']}")
    print(f"Player O device: {devices['O']}")

    if gpu_count == 1:
        print(
            "Single-GPU mode: two independent "
            "competitor processes share device 0."
        )

    print("Player X strategy: Minimax")
    print("Player O strategy: Heuristic")

    board = ["."] * 9
    player = starting_player
    turn = 1

    print_board(board)

    while True:
        print("-" * 55)
        print(f"TURN {turn}: Player {player}")

        move = gpu_move(
            player, devices[player], board
        )

        if move not in range(9):
            raise RuntimeError("Invalid move")

        if board[move] != ".":
            raise RuntimeError("Illegal move")

        board[move] = player

        print(f"Selected cell: {move + 1}")
        print_board(board)

        winner = check_winner(board)

        if winner:
            print("=" * 55)

            if winner == "Draw":
                print("FINAL RESULT: Draw")
            else:
                print(f"FINAL RESULT: Player {winner} wins!")

            print(f"Total turns: {turn}")
            print("=" * 55)

            return winner

        player = "O" if player == "X" else "X"
        turn += 1

        time.sleep(delay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--delay", type=float, default=0.5
    )

    parser.add_argument(
        "--start", choices=["X", "O"], default="X"
    )

    parser.add_argument(
        "--games", type=int, default=1
    )

    args = parser.parse_args()

    if args.games < 1 or args.delay < 0:
        parser.error("Invalid games or delay")

    results = {"X": 0, "O": 0, "Draw": 0}

    for game in range(args.games):
        print(f"\nGAME {game + 1}")

        winner = play_game(
            args.delay, args.start
        )

        results[winner] += 1

    print("\nCOMPETITION SUMMARY")
    print(f"Minimax wins: {results['X']}")
    print(f"Heuristic wins: {results['O']}")
    print(f"Draws: {results['Draw']}")