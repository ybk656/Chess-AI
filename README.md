# Chess AI

A Python and `tkinter` chess engine featuring **alpha-beta pruning**, **iterative deepening**, an **opening book**, and **temporal-difference (TD) weight updates** learned from completed games.

## Features

- **Game Modes:** Play as White or Black against the AI, watch `AI vs AI`, or run continuous self-training (`Eğit (durmadan)`).
- **Difficulty Levels:** Configurable time and depth limits (`Kolay`, `Orta`, `Güçlü`).
- **Search Engine:** Transposition table, killer and history heuristics, null-move pruning, quiescence search, and a live evaluation bar.
- **Learning System:** Extracts features from quiet positions and updates evaluation weights stored in `ogrenilen.json` after games finish while preserving existing progress across runs.
- **Opening Book:** Selects opening moves from predefined lines before switching to full search.

## Setup and Run

### Requirements
- Python 3.10+ (`tkinter` is typically included with standard Python installations)
- `chess` library

```bash
pip install chess
