# Four Knights

Open FourKnights.html in a browser for the recorded tournament. Press Play. At 5× the whole replay takes about two minutes. The standings update as games finish. Use the fixtures or slider to skip ahead. This works offline without Python.

## Live arena on Windows

Extract the whole folder. In PowerShell inside FourKnights, use your existing Python environment or run the commands below. Python 3.12 was tested on Linux. Windows and CUDA were not tested.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe check.py
.\.venv\Scripts\python.exe app.py
```

Open http://127.0.0.1:8001/ and choose Tournament, Match, Play or Replay. Use 75 ms and Max speed for a quick presentation or 200 ms and level 10 to match the recorded settings. Press Ctrl+C in the terminal to stop. If your original environment already has the packages, use python app.py. All four trained checkpoints are included. No training, database or Stockfish is needed for play. Set STOCKFISH_PATH to an engine executable before launch to enable optional position analysis. The players never call it.

Each pair plays both colors from one common opening. Each model sees all three openings. Games score 1, ½ or 0, with shared places on ties. Threefold repetition, 100 reversible plies and the 240-ply exhibition limit count as draws. Search uses a soft clock. Speed and final results vary across runs. The recorded result is one exhibition, not an Elo estimate.

## What the four systems do

- Policy ResNet learns move preferences with residual convolutions and a scoring head for legal moves.
- Value MLP learns an outcome score with a material skip connection. Alpha-beta evaluates leaves with that score plus material and positional bonuses. FastValue folds one-hot inputs into CPU lookup tables.
- Chess Transformer applies attention across legal move tokens with board context. It uses a second head to rerank promising moves by opponent value.
- AlphaZero-style MCTS uses a gated residual policy/value network and PUCT visits. Its initial training uses human games. Optional self-play is separate.

All four use a shared tactical search with iterative deepening, alpha-beta and capture extensions. The three policy players influence root ordering and scores. MCTS combines visit and policy preferences. This compares hybrid systems. Difficulty controls sampling, search time, depth and simulation limits in engine.py. Level 10 removes random sampling. Levels are presets with no measured Elo mapping.

## Training

The shipped CPU run used the first 16,000 PGN records of the supplied lichess_elite.pgn. Both players needed 2000+ ratings. We sampled up to 16 plies per game from 15,820 distinct move sequences. A deterministic split by game yielded 226,647 training, 12,971 validation and 13,325 test positions. Positions can repeat across games. The side to move always plays up, and only legal candidates enter the policy loss. Values predict recorded game results, including time losses. Validation loss selected each checkpoint. See weights/*.json for parameters, epochs and exact metrics.

| Network | Test legal top 1 | Top 3 | Decisive sign | Outcome MSE |
| --- | ---: | ---: | ---: | ---: |
| ResNet | 40.05% | 66.96% | — | — |
| Value MLP | — | — | 59.69% | 0.7943 |
| Transformer | 34.80% | 61.28% | 60.22% | 0.7818 |
| AlphaZero-style | 40.03% | 67.15% | 58.25% | 0.8077 |

Sign accuracy uses 11,293 decisive examples. Top 1 and top 3 measure agreement with the human move before search.

Run from this folder with your environment active. Adjust the input PGN path. Keep new weights separate. The large PGN and original checkpoints stay in your original project.

```powershell
python prepare.py --pgn ../data/lichess_elite.pgn --workers 7
python train.py --out rerun --models resnet az --threads 3 --epochs 5
python train.py --out rerun --models value --threads 1 --epochs 10 --batch 512
python train.py --out rerun --models transformer --threads 2 --blocks 1 --width 32 --epochs 5
python tournament.py --weights rerun --out rerun_games --ms 200 --workers 3
python export.py --results rerun_games --out Rerun.html
```

For a larger experiment on a CUDA-enabled PyTorch installation, check torch.cuda.is_available() first. These settings are a starting point. Reduce batch size if memory runs out. This expanded run covers the previous external benchmark block, so choose fresh positions for future comparisons.

```powershell
python prepare.py --pgn ../data/lichess_elite.pgn --games 70000 --samples 16 --out big --workers 4
python train.py --data big --out large --device cuda --width 64 --blocks 3 --batch 128 --epochs 12
$env:CHESS_WEIGHTS = (Resolve-Path large).Path
python app.py
```

Optional python self_play.py writes candidate/az.pt. It masks the value loss for truncated games. Compare separately before adopting. Only a smoke test was run for self-play.

## Move-quality check

Results in judge.json and judge.csv compare original level 5 against final level 10 on 80 games after skipping 40,000 PGN records, one sampled board each. Stockfish 17.1 searched 12,000 nodes per reference or forced candidate. Loss from the reference is clipped to 0–1,000 centipawns, with mate scored at 10,000. These are approximate estimates. The original players averaged 7.7–697 ms versus about 201 ms here. Differences include both search and training. To repeat, run benchmark.py old with --project pointing to the original root and --pgn pointing to the database, then benchmark.py new with the same --pgn, then benchmark.py judge --stockfish with the engine path. Run in a separate copy to preserve the bundled CSVs.

The first exhibition and initial 80-position check are in first_run. That run used the slower PyTorch Value MLP at search leaves and the benchmark offset was 30,000. The final exhibition uses the accelerated equivalent evaluator. Results vary with search depth and timing. The offline replay and results/ correspond to the final run.

Chess piece SVGs by Cburnett via python-chess, CC BY-SA 3.0. Attribution and license links appear in the viewer.
