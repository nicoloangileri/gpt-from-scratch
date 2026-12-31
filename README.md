# gpt-from-scratch

[![CI](https://github.com/nicoloangileri/gpt-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/nicoloangileri/gpt-from-scratch/actions/workflows/ci.yml)

A 15M-parameter Transformer, written from scratch in PyTorch, that learned chess from one
billion Stockfish-annotated examples on Kaggle's free GPUs. It reads a position and a move
and predicts how good the move is. With a tree search on top it plays on Lichess.

I used it to look at one question: if you can't afford more training data, how much of it
can search make up for?

- On puzzles, search is a flat bonus: 7 to 8 points for every model, whether it saw 100M
  examples or 1B.
- In games, 500M examples with 8 simulations per move beat 1B examples with no search by 151
  Elo. When both sides search, twice the data was worth more than twice the search in two
  matches out of three ([details](#search-against-data)).
- With no search at all the model solves **68.0%** of 10,000 Lichess test puzzles, and
  **78.9%** after a 4-hour fine-tune on other puzzles. A ten-line rule that grabs the most
  valuable hanging piece solves 27.4%.
- As the bot [`imbotterthanyou`](https://lichess.org/@/imbotterthanyou) it reached **1855**
  rapid on Lichess, with 64 simulations per move.
- Scoring all the moves of a position is 6.3x to 8.0x faster on a CPU than the plain way,
  with the same answers, and using both GPUs of a free session makes training 1.86x faster
  ([details](#systems)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/curve_dark.svg">
  <img alt="Puzzle accuracy against training examples seen: flat near 20% up to 20M examples and below the 27.4% heuristic, then 30.3% at 50M, 49.1% at 100M, 60.3% at 225M, 64.8% at 500M and 68.0% at 1B; puzzle fine-tunes take the 225M model to 74.6%, the 500M model to 77.5% and the 1B model to 78.9%" src="results/curve_light.svg">
</picture>

The logs behind the numbers are in [`results/`](results/). Every experiment, including the
ones that led nowhere, is in [`EXPERIMENTS.md`](EXPERIMENTS.md).

**How** it was built. I designed, implemented, and drove this project end-to-end, using an AI assistant (Claude) strictly as a technical pair-programmer to speed up debugging, assist with experiment execution, and polish documentation. "From scratch" means that the model is implemented here, in
[`src/model.py`](src/model.py), rather than imported from a library. Its skeleton follows
Karpathy's [nanoGPT](https://github.com/karpathy/nanoGPT) (MIT), and the fused LayerNorm in
[`src/kernels/`](src/kernels/) takes its two-stage backward from Triton's `05-layer-norm`
tutorial (MIT). What was reimplemented from DeepMind's ChessBench is listed in
[`NOTICE`](NOTICE).

## The curve

The model learns from the Stockfish 16 annotations of DeepMind's ChessBench. A position and
a move go in as 78 tokens, a distribution over 64 buckets of win probability comes out, and
the legal move with the best expected value is played. This is what the free GPU hours
bought:

| training examples | T4 hours of that run | puzzles solved |
|---|---|---|
| 10M | 1.5 | 20.9% |
| 30.7M | 5.3 | 23.7% |
| 50M | 10.0 | 30.3% |
| 100M | 21.4 | 49.1% |
| 225M | -- | 60.3% |
| 500M | 23.8 on two T4s | 64.8% |
| 1B | 42.3 on two T4s | [**68.0%**](results/36_chess_1B_eval.json) |
| 1B, then 12k steps on puzzles | 3.8 | [**78.9%**](results/37_results_1B_w03.json) |

From 225M up, each run continues the model of the row above, so its hours only cover the
examples it adds. Some notes on reading the table (the rest are
[here](EXPERIMENTS.md#puzzles-and-training)):

- Below 50M examples every model is worse than the ten-line rule. After that, doubling the
  data buys less each time: 18.8 points from 50M to 100M, 3.2 from 500M to 1B.
- 68.0% is what Stockfish's annotations alone teach, which is the setting of DeepMind's
  paper. 78.9% comes after training on other Lichess puzzles too, which the paper never
  does, so only the first number compares with theirs. The 10,000 test puzzles were excluded
  by id, and the checkpoint was chosen by validation loss, never by puzzle accuracy.
- Each row is a single training run. When I repeated the 50M one it scored 35.6% instead of
  30.3%, so I wouldn't read much into the small steps between rows.
- Solving puzzles is not the same as playing well. A puzzle fine-tune took the 225M model
  from 60.3% to 74.6% and made it about 100 Elo weaker in games without search.

### Distance to the paper

DeepMind's 9M-parameter ChessBench model solves **88.9%** of the same puzzles. It is smaller
than this one and learned from the same data, but it saw about 41 billion examples, 41 times
more. Here it is with other rows of Table 1 of the paper ([Ruoss et al.
2024](https://arxiv.org/abs/2402.04494)) and with this repo:

| agent | search | Lichess blitz against bots | puzzles |
|---|---|---|---|
| ChessBench 9M (DeepMind) | none | 2054 | 88.9% |
| ChessBench 270M | none | 2299 | 95.4% |
| Leela Chess Zero T82 | 400 simulations | 2620 | 99.6% |
| GPT-3.5-turbo-instruct | none | 1755 | 66.5% |
| this repo, the 1B model | none | [**1508**](results/52_lichess_searchless_blitz_session.json) (1425 to 1579) | 68.0% |
| this repo, the bot | 64 simulations | [**1784**](results/44_lichess_mcts64_blitz_session.json) (1691 to 1872) | 87.6%* |

\* the first 2,000 puzzles only, with a root fine-tuned on other Lichess puzzles.

Without search it plays about 550 points below the 9M model and 250 below GPT-3.5, and the
64 simulations are worth about 280. The paper's games are from early 2024, against a
different pool of bots, so the ratings only compare roughly
([why](EXPERIMENTS.md#distance-to-the-paper-in-full)).

## Search and the Lichess bot

The network scores every legal move of a position in one call, so search on top of it is
cheap. There is alpha-beta in [`src/search.py`](src/search.py) and a tree search in
[`src/mcts.py`](src/mcts.py), with no random playouts and at most one network call per
simulation. Two choices made a difference:

- A move gets the lower of two values: what the network says about it directly, and what
  comes back from searching the positions after it. Otherwise the search goes looking for
  the positions the network gets wrong.
- The puzzle fine-tune scores the moves at the root and the base model scores everything
  below. The fine-tune is better at ranking moves and worse at judging the positions after
  them.

Changes to how the bot plays were decided by matches ([`src/match.py`](src/match.py)). The
games start from balanced positions of the held-out test shard, each played twice with
colours swapped, and the rule was written before them: change only if the 95% interval,
clustered by position, excludes zero.

| step | against | games | Elo (95% interval) | adopted | log |
|---|---|---|---|---|---|
| alpha-beta, depth 2 | the 1B model without search | 1,600 | +165 (150 to 180) | yes | [38](results/38_match_1B_hybrid_vs_1B_d1_part0.json) |
| fine-tune at the root | the 1B model alone, both at depth 2 | 1,600 | +28 (14 to 42) | yes | [38](results/38_match_1B_hybrid_vs_1B_d2_part0.json) |
| a third ply (500M model) | depth 2 | 400 | +15 (-8 to 37) | no | [34](results/34_match_500M_d3_vs_d2_part0.json) |
| tree search, 32 simulations | depth 2 | 1,600 | +115 (101 to 130) | yes | [39](results/39_match_mcts32_vs_bot_part0.json) |
| 64 simulations | 32 | 1,250 | +56 (42 to 70) | yes | [41](results/41_match_mcts64_vs_mcts32_part0.json) |
| prior temperature 0.1 | 0.05, both at 64 | 1,000 | +14 (-1.5 to 29) | no | [45](results/45_match_mcts64_c0.3_tau0.1_vs_bot_part0.json) |
| 128 simulations | 64 | 766 | +35 (18 to 52) | with 3+ minutes left | [46](results/46_match_mcts128_vs_mcts64_part0.json) |
| 512 simulations | 128 | 394 | +95 (71 to 119) | for a GPU session, not played yet | [53](results/53_mcts512_match_analysis.json) |

[`src/lichess_bot.py`](src/lichess_bot.py) plays other bots online, in Kaggle CPU sessions of
up to 11 hours:

| session | bot | speed | games | won-drawn-lost | performance (95% interval) | log |
|---|---|---|---|---|---|---|
| 18 Nov 2026 | depth 2 | rapid | 66 | 34-4-28 | 1804 (1720 to 1892) | [38](results/38_lichess_1B_hybrid_session.json) |
| 25 Nov | tree search, 64 simulations | rapid | 43 | 19-12-12 | **1933** (1830 to 2048) | [43](results/43_lichess_mcts64_session.json) |
| 26 Nov | the same | blitz | 60 | 23-8-29 | 1784 (1691 to 1872) | [44](results/44_lichess_mcts64_blitz_session.json) |
| 16 Dec | the 1B model, no search | blitz | 91 | 19-24-48 | 1508 (1425 to 1579) | [52](results/52_lichess_searchless_blitz_session.json) |

Performance is the opponents' mean rating plus 400 log10(s / (1 - s)), where s is the score.
A night online leaves a wide interval, so the matches decide and the sessions are a check.
So far they agree. What went wrong while running the bot is in
[EXPERIMENTS.md](EXPERIMENTS.md#search-and-the-lichess-bot).

## Search against data

The paper's models never search, and this one has seen 41 times fewer examples. How much of
that gap can search make up for? Jones ([2021](https://arxiv.org/abs/2104.03113)) measured
something similar on the board game Hex, in compute: ten times the training was worth about
fifteen times the search. Here I count training examples, and the game is chess.

On puzzles, search helps every model by the same amount. This is the same model after 100M,
225M, 500M and 1B examples, with none to 256 simulations per move:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/search_curve_dark.svg">
  <img alt="Puzzles solved against simulations per move for the 15M model after 100M, 225M, 500M and 1B training examples: from none to 256 simulations, 48.1% to 56.2%, 59.0% to 66.3%, 62.7% to 69.8% and 66.8% to 74.8%; the four curves run parallel" src="results/search_curve_light.svg">
</picture>

Every model gains 7 to 8 points and the lines run parallel, so the gap between them never
closes. About 8 simulations make up for a doubling of the data where that is worth 4 points.
From 100M to 225M the extra data is worth 11, and 256 simulations are not enough.

In games it depends on whether the opponent searches too. Side A has less data and more
search:

| A | B | games | Elo for A (95% interval) |
|---|---|---|---|
| 500M, 8 simulations | 1B, no search | 1,600 | **+151** (138 to 165) |
| 100M, 256 simulations | 225M, no search | 660 | **+109** (89 to 129) |
| 500M, 16 simulations | 1B, 8 simulations | 1,600 | **-4** (-17 to +9) |
| 500M, 32 simulations | 1B, 8 simulations | 1,600 | **+33** (21 to 45) |
| 225M, 16 simulations | 500M, 8 simulations | 1,600 | **-108** (-121 to -95) |
| 500M, 32 simulations | 1B, 16 simulations | 1,408 | **-24** (-37 to -11) |

- Against an opponent that doesn't search, a little search beats twice the data, even though
  on puzzles the first pair is level and in the second A is behind. My guess, not tested
  directly: a puzzle scores the moves of one line, a game is lost by its worst move, and
  search removes blunders.
- When both sides search, twice the search ties with twice the data in one match and loses
  in the other two. Jones found the same direction on Hex, where doubling the training was
  worth a little more than doubling the search.

Each amount of data is a single training run, with one setting of the search. The intervals
cover the games, not how much a training run moves by itself. Rules, logs and full tables
are in [EXPERIMENTS.md](EXPERIMENTS.md#search-against-data).

## Systems

| training throughput on Kaggle's T4s | samples/s | MFU |
|---|---|---|
| baseline | 1537 | 17.1% |
| + fused AdamW | 1750 | 19.5% |
| + torch.compile, batch 1024 | 1849 | 20.6% |
| + the session's second T4, DDP | **3,546** | 19.8% per GPU |

- [`src/fast_eval.py`](src/fast_eval.py) scores all the moves of a position together. The
  move is the last token and attention is causal, so the position runs once and every legal
  move reads its cached keys and values. It is 6.3x faster on a Mac CPU and 8.0x on
  Kaggle's, with the same answers.
- A Kaggle GPU session has two T4s and the quota counts the session. DDP on both is 1.86x
  faster than one, measured back to back, and a run split across sessions matches an unsplit
  one bit for bit.
- The fused LayerNorm in Triton ([`src/kernels/layernorm.py`](src/kernels/layernorm.py)) is
  1.5-1.9x faster than eager PyTorch at the training batch sizes, but only about 3% end to
  end, because LayerNorm is a small share of the step.

Measurements and dead ends are in [EXPERIMENTS.md](EXPERIMENTS.md#systems).

## Mistakes

The main ones (the full list is in
[EXPERIMENTS.md](EXPERIMENTS.md#what-was-learned-the-hard-way)):

- For ten days every puzzle accuracy here was wrong: a "fix" had made it score the
  opponent's moves. The check behind it compared the moves with the same moves in another
  notation, so it could only agree.
- Most of the models at that point were worse than a ten-line rule, and it only showed when
  that rule was run on the same puzzles.
- For a month the runs trained on one of the two GPUs they were given.
- Alpha-beta made the network's errors worse instead of averaging them out, because it goes
  looking for the positions where the network is most wrong. That is why a move gets the
  lower of its two values.

## Related work

- Ruoss et al. 2024, [Amortized Planning with Large-Scale Transformers: A Case Study on
  Chess](https://arxiv.org/abs/2402.04494): the dataset, the task and the test puzzles used
  here, and the searchless models this one is measured against.
- Jones 2021, [Scaling Scaling Laws with Board Games](https://arxiv.org/abs/2104.03113):
  training compute against search compute, with AlphaZero on Hex.
- Schultz et al. 2024, [Mastering Board Games by External and Internal Planning with Language
  Models](https://arxiv.org/abs/2412.12119): tree search on top of a language model trained
  on board games. In chess it keeps getting stronger from 100 to 2,000 simulations.
- Silver et al. 2017, [Mastering Chess and Shogi by Self-Play with a General Reinforcement
  Learning Algorithm](https://arxiv.org/abs/1712.01815): the selection rule of the tree
  search (PUCT).
- [Imani and White 2018](https://arxiv.org/abs/1806.04613) and [Farebrother et al.
  2024](https://arxiv.org/abs/2403.03950): the HL-Gauss loss of the paper, tried here and
  [not adopted](EXPERIMENTS.md#the-papers-loss-and-how-much-a-training-run-moves-by-itself).

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                     # CPU, a few minutes; the Triton tests skip without CUDA
```

One shard end to end (1.34 GB download, packs to .bin, trains, scores puzzles):

```bash
mkdir -p data/chessbench
BASE=https://storage.googleapis.com/searchless_chess/data
curl -o data/chessbench/action_value-00000.bag \
     $BASE/train/action_value-00000-of-02148_data.bag
curl -o data/chessbench/puzzles.csv $BASE/puzzles.csv

python -c "from src.chess_data import prepare_chessbench; \
           prepare_chessbench(['data/chessbench/action_value-00000.bag'], 'data/chess')"
python -m src.train_chess --config configs/chess.yaml
python -m src.puzzles_eval --ckpt checkpoints/chess_best.pt \
       --puzzles data/chessbench/puzzles.csv --num 10000
```

Any key in the YAML can be overridden on the command line (`--device cpu`, `--max_steps
5000`), and a key that doesn't exist is reported. Seeds are fixed. The project started as a
language model, and that part still works:

```bash
python -c "from src.data import prepare; prepare('data/tinystories.txt', 'data/tinystories')"
python -m src.train --config configs/config.yaml
python -m src.sample --ckpt checkpoints/best.pt --prompt "Once upon a time"
```

## Layout

```
src/model.py          the Transformer (attention, MLP, LayerNorm, generate)
src/chess_data.py     ChessBench reader, FEN tokenizer, 1968-move vocabulary
src/train_chess.py    training loop (resume, warm restart, deadlines)
src/puzzles_eval.py   puzzle accuracy
src/agreement_eval.py move-by-move agreement with Stockfish
src/search.py         alpha-beta on top of the network
src/mcts.py           tree search on top of the network
src/match.py          matches between two players, Elo with an interval
src/fast_eval.py      every move of a position at the cost of one
src/lichess_bot.py    the bot; its token comes from the environment or an owner-only file
src/kernels/          fused LayerNorm in Triton, with its benchmark
kaggle_chess/         builds the Kaggle notebooks, each with the rule of its experiment
  notebooks/          those notebooks, one folder each
results/              the logs behind the numbers
```

## Still open

- How much does a training run move by itself above 50M examples? Every comparison between
  amounts of data here rests on one run each, so with more compute I would start by
  repeating them with other seeds.
- The bot at 512 simulations on a GPU is built and tested, but it hasn't played yet (`python
  kaggle_chess/build_lichess_bot.py --gpu`).
- The trained checkpoints are not public.

Apache-2.0 ([LICENSE](LICENSE)); attributions are in [NOTICE](NOTICE).
