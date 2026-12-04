# Competing GPUs: CUDA Tic-Tac-Toe

## Overview

This project implements an autonomous Tic-Tac-Toe competition between two GPU-based competitors using CUDA C++ and Python.

## Competitor Strategies

- Player X uses a recursive Minimax algorithm to evaluate possible future game states.
- Player O uses a heuristic strategy that prioritizes winning moves, blocking opponent moves, occupying the centre and selecting corner positions.

Each CUDA thread independently evaluates a candidate move.

## GPU Configuration

When two physical CUDA GPUs are available, the competitors are assigned to device 0 and device 1 respectively.

When only one physical GPU is available, the competitors execute as separate processes sharing device 0. This supports single-GPU educational environments.

## Requirements

- NVIDIA CUDA-compatible GPU
- CUDA Toolkit and nvcc
- Python 3
- GNU Make

## Build

```bash
make build
```

## Execute

```bash
bash run.sh
```

Run multiple games:

```bash
bash run.sh --games 3 --delay 0
```

Allow player O to start:

```bash
bash run.sh --start O
```

## Game Visualization

The Python controller displays the Tic-Tac-Toe board after each move. It also reports candidate move scores, GPU device information, selected moves, kernel execution times and the final result.

## Synchronization

Each competitor runs in a separate process. The controller waits for the current competitor to finish and validates its move before updating the board and invoking the next competitor.

## Limitations

Tic-Tac-Toe is a relatively small computational problem, so GPU utilization is limited. The purpose is to demonstrate competing GPU decision-making processes rather than establish a performance advantage over CPU implementations.

Future extensions could include Connect Four, parallel game-tree search, GPU-based tournaments and more sophisticated competing strategies.