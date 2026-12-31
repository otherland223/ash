# ash

**Learned legs for an LLM agent.** A 2.7M-parameter JEPA world model and a topological memory,
both learned from pixels, walk a Game Boy character (Pokémon Red) to wherever Claude points.
With these legs, the smallest Claude model crosses Viridian Forest in 8 decisions for $0.003. That
is the same success rate as Claude Opus without legs, at about 1/170 of the cost.

[![Tests](https://github.com/otherland223/ash/actions/workflows/tests.yml/badge.svg)](https://github.com/otherland223/ash/actions/workflows/tests.yml)
[![Release](https://img.shields.io/github/v/release/otherland223/ash)](https://github.com/otherland223/ash/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> Research code, not a product. The ROM, save states, recorded frames and trained checkpoints are
> **not** included (see [What is not included](#what-is-not-included)). Every number below has to
> be regenerated from your own cartridge dump.

## The idea

LLM agents that play Pokémon spend most of their calls on walking. Each step is a full model
request with a screenshot, and a model that misreads one corridor can loop for hundreds of turns.
The well-known harnesses solve this with a pathfinder that reads the game's map from memory (RAM):
Claude Plays Pokémon has a Navigator, Gemini Plays Pokémon a Pathfinder sub-agent, and the
PokéAgent baseline uses A*.

ash asks whether that walking can be **learned from pixels** instead, like a pair of legs.
The language model keeps the language jobs: it reads the screen, decides where to go next and
handles dialogs. It hands the walking to a small learned system that never reads RAM.

<p align="center">
<img src="assets/how-it-works.svg" width="900" alt="Claude reads the screen and names a place. The learned legs (a JEPA encoder, a topological memory and a button controller, all trained from pixels) press the buttons that walk there. Game RAM is only a referee: it stops walks and scores the task, and neither Claude nor the legs see it.">
</p>

## Results

**Task:** Viridian City → Route 2 → Viridian Forest → Pewter City, the first long walk of the game.
The harness, tools and limits are the same for every row (150 decisions, 5 episodes per row unless
noted). All runs go through the `claude` CLI. `$` is the token cost at API prices.

<p align="center">
<img src="assets/cost-chart.svg" width="900" alt="Haiku alone fails 0 of 5. Sonnet and Opus succeed without legs for about $0.50 per episode. Haiku with the ash legs succeeds 5 of 5 for $0.0033, about 1/170 of the Opus cost.">
</p>

| Model | Help | Success | Decisions | Button presses | $ / episode |
|---|---|---|---|---|---|
| Haiku 5.5 | none (screen only) | 0/5 | 150 (limit) | 402 | 0.079 |
| Haiku 5.5 | list of named places, as text | 0/5 | 150 (limit) | 508 | 0.089 |
| Haiku 5.5 | hand-written BFS legs (one screen, RAM grid) | 0/3 | 150 (limit) | 3,915 | 0.111 |
| Sonnet 5.6 | list of named places, as text | 5/5 | 62 (46–86) | 341 | 0.491 |
| Opus 5.6 | list of named places, as text | 5/5 | 36 (33–42) | 281 | 0.562 |
| **Haiku 5.5** | **ash legs** | **5/5** | **8.2** (5–12) | 234 | **0.0033** |
| Sonnet 5.6 | ash legs | 5/5 | 10.8 (10–12) | 255 | 0.070 |
| Opus 5.6 | ash legs | 5/5 | 12.2 (10–14) | 258 | 0.139 |
| Haiku 5.5 | oracle legs (full map from RAM, the ceiling) | 5/5 | 8.2 (7–9) | 315 | 0.0032 |

What this shows:

- **The legs turn the cheapest model from 0/5 into 5/5.** The same model gets the same place names
  as text and still fails. Knowing *where* to go is not enough. It has to walk there.
- **Larger models can walk by themselves**, at a price. Sonnet and Opus succeed without legs, but
  they need 36–62 decisions and about $0.50 per episode. Haiku with legs needs 8 decisions and
  $0.003: about 150–170× cheaper.
- **The legs help every model.** With legs, Sonnet needs 11 instead of 62 decisions and gets 7×
  cheaper. Opus needs 12 instead of 36 and gets 4× cheaper.
- **The learned legs match the oracle.** Legs with the full map from RAM need the same 8.2 decisions.

### Navigation alone

Here no LLM is involved. The goal is a screenshot, and the legs walk there from pixels.

<p align="center">
<img src="assets/forest-start-goal.png" width="560" alt="Two Game Boy screens from Viridian Forest: an example start on the left and goal on the right. The two look almost the same, which is why the legs need a memory.">
<br><sub>An example start (left) and goal (right) in Viridian Forest, as the legs see them. Many forest screens look almost the same.
Pokémon Red screens © Nintendo, Creatures, Game Freak, shown for commentary.</sub>
</p>
The results are success rate and SPL (1.0 = shortest path every time).

| Forest | Route 2 | Route 22 | Known terrain | Across buildings to Pewter | 7 places × 3 starts |
|---|---|---|---|---|---|
| 100% (0.94) | 100% (0.97) | 100% (0.67) | 100% (0.97) | 8/8 starts | 21/21 |

On 300 random start and goal pairs in the forest, the final legs reach 300/300.
Trips to two named places, Haiku alone against Haiku with legs: 2/10 against 20/20. On
[PokeBench](https://github.com/Biabuyan/pokebench) S2 (wild battles on), with an earlier version of
the legs: 0/5 against 5/5, 100 against 53 decisions.

### What each part contributes

We removed one part at a time on the 300 forest pairs (2 seeds × 150):

| Legs | Success | SPL |
|---|---|---|
| Final: memory + replay of recorded moves + world-model MPC | 300/300 | 0.94 |
| Memory + replay, MPC replaced by random buttons | 300/300 | 0.94 |
| Memory + world-model MPC, no replay | 211/300 (70%) | 0.64 |
| Memory + random buttons, no replay | 3/300 | |
| World-model MPC alone (no memory) | 90/300 (30%) | |
| Random buttons | 2/300 | |

- **The memory does the long-range work.** 99% of the final legs' moves are replays of recorded
  moves along a route through the memory graph.
- **The encoder matters, the predictor less so.** The encoder's embedding is half of the
  memory's key. On recorded ground, the action predictor adds nothing measurable. It only matters
  without replay, where it lifts success from 1% to 70%.
- **The predictor's horizon is the limit.** It imagines 4 steps ahead and scores them by embedding
  distance, which ignores walls. We trained a head that predicts the real number of steps between
  two screens instead. On held-out episodes its rank correlation with the true step count is
  0.97, against 0.23 for embedding distance. Alone, MPC with this head reaches 45% instead of 30%, and long trips 33% instead of
  10%. Inside the memory, where the next sub-goal is only 5 nodes ahead, embedding distance is
  still better (70% against 57–64%).

The full record, with dates and every failed attempt, is in
[docs/LAB_NOTEBOOK.md](docs/LAB_NOTEBOOK.md).

## How ash compares with other Pokémon agents

| Project | How it walks | What the walker sees | Scope |
|---|---|---|---|
| [Claude Plays Pokémon](https://latent.space/reading/claude-plays-pokemon/) | Navigator to a tile visible on screen | screen + location text from RAM | whole game (Red finished by Opus 4.7, 2026) |
| [Gemini Plays Pokémon](https://rentry.co/gpp-about-20250612) | Pathfinder sub-agent (an LLM doing BFS) | RAM minimap as text | whole game (Blue in ~406 h) |
| [PokéAgent Challenge](https://arxiv.org/html/2603.15563) baseline | A* | map from RAM | Emerald up to the first gym |
| [PokeDreamer](https://github.com/xoTEMPESTox/PokeDreamer) | skills trained inside a diffusion world model | pixels, but its LLM planner reads RAM | first badge |
| **ash** | learned legs: JEPA + topological memory | pixels only, RAM is a referee | Viridian → Pewter, on recorded ground |

For a sense of scale: an independent, unverified single run of a frontier model with screen
input only reports 1,381 turns and about $50 to reach Pewter
([source](https://dev.to/qingze_hu_c4c251c1b353ede/i-replicated-the-vision-only-pokemon-run-anthropic-showcased-on-the-fable-5-launch-page-then-i-35ah)).
**ash gets there in 8 decisions and $0.003.**

**This is not a fair race.** The others play the whole game, with battles, on ground they never
trained on. ash covers about 1% of the game, and its legs were trained on that ground. What ash
shows is narrower: on known ground, a small learned model can replace a RAM pathfinder, and then
the smallest LLM is enough.

## How it works

- **World model** ([EB-JEPA](https://github.com/facebookresearch/eb_jepa) recipe, 2.7M params):
  an IMPALA CNN encoder turns a screen into an embedding. A GRU predictor imagines the next
  embedding for each button. Trained on 512k frames of random play.
- **Topological memory**: a graph of about 11.7k places built from the recorded play. A place is
  keyed by its embedding plus an 8×8 thumbnail. The embedding part of the distance is capped,
  because the encoder is unreliable on screens it never saw. Edges are recorded moves. Indoor
  screens only match after the same door. Dijkstra finds the route.
- **Controller**: replay the recorded button of the next edge on the route. If the screen does
  not change, fall back to MPC: imagine all 4⁴ button sequences, score each by its distance to a
  place 5 hops ahead, press the first button, plan again.
- **Claude's tools**: `press(buttons)`, `go_to(place)` (named places with a goal screenshot) and
  `walk_to(col, row)` (point at a tile on a grid drawn over the screenshot). Each decision is one
  stateless request: the task, the last 20 actions, Claude's own note and the current screenshot.
- **What reads RAM.** Claude never sees a RAM value, and the legs choose every button from pixels
  and their own memory. The harness reads RAM as a referee: it stops a walk on arrival, at a
  battle or at an open text box (then it presses B), and it scores the task. Training also uses
  RAM, for probes and for the labels of the distance head.

Design notes and known gaps: [docs/design.md](docs/design.md).

## Caveats

- **Recorded ground.** The legs were trained on the areas they are tested on. On **unrecorded**
  ground (north Pewter), they reach 3/4 goals after one exploration walk, 0/4 before it. That
  exploration walk uses a privileged explorer that reads RAM, and the same four goals were used to
  develop the fixes, so 3/4 is not a held-out result.
- **Story flags and repel.** Flags are set in RAM to open the road north and to mark the forest
  trainers as beaten. A repel keeps wild battles away, except in the PokeBench test.
- **Small samples**: 3–5 episodes per row, one game, one encoder family.
- **The BFS baseline** sees the walkable tiles of the current screen only (read from RAM) and treats
  ledges as walls. A full-map planner reaches the oracle row.
- **Costs** are API-price estimates from token counts. On a Claude subscription nothing is billed per
  token.

## What is not included

| Not in this repo | Why | How to get it |
|---|---|---|
| ROM | copyrighted | dump your own cartridge, see [roms/README.md](roms/README.md) |
| Save states, recorded frames, screenshots, GIFs (except the one example image above) | contain game imagery | generated locally by the scripts below |
| Trained checkpoints and memories (`runs/jepa_*`) | trained on game frames | train locally (Reproduce, step 3) |
| Datasets (`data/nav_v*`) | game frames | recorded locally (Reproduce, step 2) |

Included: all code, and the Claude run logs (`runs/m4_*/*.json`, `runs/m5_models/*.json`: tool
calls, Claude's notes and token counts, no images).

## Requirements

- Linux, Python 3.12, [uv](https://docs.astral.sh/uv/).
- Pokémon Red (English, Game Boy) as `roms/red.gb`.
- One NVIDIA GPU for training. An RTX 5070 Ti (16 GB) was used. One training run takes 14–33 min.
  `pyproject.toml` pins the CUDA 12.8 PyTorch wheels. Edit `[tool.uv.sources]` for another CUDA
  version. Navigation and play also run on the CPU (`GBNAV_DEVICE=cpu`).
- The EB-JEPA code next to this repo (the model classes are imported from it):

  ```bash
  git clone https://github.com/facebookresearch/eb_jepa ../eb_jepa
  git -C ../eb_jepa checkout 966e61e9285b   # version used here
  ```

  Optional, only for the LeWM comparison (`scripts/train_lewm.py`):
  `git clone https://github.com/lucas-maes/le-wm ../le-wm` (commit `8edfeb336732`).
- For Claude runs, use either the `claude` CLI logged in (`--brain claude-code`, used for all
  results here) or `ANTHROPIC_API_KEY` with `uv sync --extra api` (`--brain claude`).

## Reproduce

```bash
uv sync

# 1. sanity: RAM addresses, start states (headless, seconds)
uv run python scripts/verify_ram.py --rom roms/red.gb
uv run python scripts/make_states.py --rom roms/red.gb          # walks past Oak, sets story flags
uv run python scripts/make_forest_states.py                     # start states for the forest task

# 2. data: start states per area, then random-policy episodes from them
#    (nav_v1 -> nav_v5: Pallet/Route 1/Viridian, + north/west Viridian, + Route 22, + Route 22 gap,
#    + Route 2/forest/Pewter; make_*_states.py writes the start states for each area)
uv run python scripts/record.py --episodes 800 --len 128 --repel --out data/nav_v1
#    extend a dataset with --states <new start states> --ep_offset <n>

# 3. train the encoder; the final v8 = from scratch on nav_v5, then two fine-tunes
uv run python scripts/train_jepa.py --data data/nav_v5 --epochs 20 --probe_pred --out runs/jepa_v6
uv run python scripts/train_jepa.py --data data/nav_v5 --epochs 5 --lr 3e-4 --probe_pred \
    --init runs/jepa_v6/latest.pt --out runs/jepa_v7     # after adding the road episodes
uv run python scripts/train_jepa.py --data data/nav_v5 --epochs 5 --lr 3e-4 --probe_pred \
    --init runs/jepa_v7/latest.pt --out runs/jepa_v8     # after adding the Route 2 corridor episodes
uv run python scripts/train_indoor_probe.py runs/jepa_v8/indoor_probe.pt runs/jepa_v8/latest.pt

# 4. memory (door context + thumbnail key), places, evaluation
uv run python scripts/build_topo.py --ckpt runs/jepa_v8/latest.pt --data data/nav_v5 \
    --doors runs/jepa_v8/indoor_probe.pt --pix_w 0.5 --out runs/jepa_v8/topo_r1_doors_pix0.5.pt
uv run python scripts/make_places.py
uv run python scripts/eval_cross.py --navs topodr-k5+jepa-latent-n2-b --ckpt runs/jepa_v8/latest.pt \
    --topo runs/jepa_v8/topo_r1_doors_pix0.5.pt

# 5. headline: Haiku on the forest task with the final legs
uv run python scripts/claude_play.py --task forest --mode nav --pointing \
    --legs topodr-k5+jepa-latent-n2-b --ckpt runs/jepa_v8/latest.pt \
    --topo runs/jepa_v8/topo_r1_doors_pix0.5.pt \
    --brain claude-code --model claude-haiku-5-5 --episodes 5 --max_calls 150 --out runs/m4_forest_final

# 6. model comparison (all rows of the results table) and the ablation
bash runs/m5_models/run.sh
uv run python scripts/eval_nav.py --testset states/testset_forest.npz --pairs 150 --seed 0 \
    --ckpt runs/jepa_v8/latest.pt --topo runs/jepa_v8/topo_r1_doors_pix0.5.pt \
    --navs topodr-k5+jepa-latent-n2-b topodr-k5+blind topod-k5+jepa-latent-n2-b jepa-latent-n2-b random --out runs/ablation_forest

# 7. optional: the steps-to-goal head (trained on memory hops, then on imagined embeddings)
uv run python scripts/train_dist.py && uv run python scripts/train_dist_pred.py
```

The training commands in step 3 match the arguments stored in the checkpoints. The episode counts
per dataset stage and the evaluation behind each table are in the notebook. For a first look
without training, step 5 also runs with `--legs bfs` (hand-written path search) or `--mode minimal`
(no legs).

## Limitations and open problems

- **Unseen ground.** The encoder's embedding jumps on screens it never saw. The memory falls back
  to pixel thumbnails there. That works after one exploration walk, but the explorer is privileged.
  An explorer that works from pixels (Claude itself) is the next step.
- **Imagination is short.** The learned steps-to-goal head helps MPC on its own but not yet inside
  the memory. Training the encoder itself on walking distance is the next experiment.
- **Recognition, not walking, limits small models** on tasks without a named target: Haiku entered
  the wrong house and claimed success.
- **Small samples**, one game, one encoder family, tuned on the areas it was tested on.

## Layout

```
src/gb_nav_jepa/
  ram.py      WRAM addresses (pret/pokered names) + RamState snapshot
  emu.py      PyBoy wrapper: tile-step actions, frames, state, walkable grid
  nav.py      BFS on the walkable grid (used to walk to start states)
  data.py     episodes -> EB-JEPA training windows, global coordinates
  wm.py       load a trained world model: encode frames, batched rollouts, probe
  planner.py  navigators: JepaPlanner (MPC), PointWalker, BfsNavigator, OracleNavigator, Random
  topo.py     topological memory over embeddings + TopoPlanner (door context, replay, latent cap)
  agent.py    Claude harness: tools, observation, API and CLI brains, tasks
  eye.py      frozen V-JEPA 2 as an alternative memory key (eye test)
scripts/
  verify_ram.py         milestone 1 checks, writes states/*.state
  make_states.py        start states past Oak, by walking
  make_*_states.py      start states per area (explore, Route 22, gap, forest, road, Route 2)
  record.py             dataset recorder -> data/<run>/ep_*.npz + meta.json
  train_jepa.py         EB-JEPA world model on game frames + position probe
  train_indoor_probe.py indoor/outdoor probe on embeddings (door context)
  train_dist.py         steps-to-goal head on memory hops
  train_dist_pred.py    the same head, fine-tuned on imagined embeddings
  train_lewm.py         LeWorldModel (../le-wm) on game frames, comparison only
  make_route.py, make_testset.py, geodesic.py   route legs, random test positions, true distances
  make_places.py        named places with goal screenshots for go_to
  build_topo.py         topological memory for a checkpoint
  eval_nav.py           navigator comparison and ablation on route legs or random pairs
  eval_cross.py         go_to from many starts to one place (cross test, place grid)
  eval_explore.py       play-and-learn on unrecorded north Pewter
  eye_test.py, eye_vjepa.py   does an encoder give one place one fingerprint?
  claude_play.py        Claude plays a task: no help, place list, or legs
  play.py               windowed play, save a start state
  dev/                  debugging traces and a demo GIF (local output only)
docs/
  LAB_NOTEBOOK.md       chronological research record, glossary of version names
  design.md             design notes and known gaps
assets/                 figures (SVG, no game imagery)
runs/m4_*/, runs/m5_models/   Claude run logs (JSON, no images)
```

## Built on

[EB-JEPA](https://github.com/facebookresearch/eb_jepa) (model and loss),
[LeWorldModel](https://github.com/lucas-maes/le-wm) (comparison),
[V-JEPA 2](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256) (eye test),
[PyBoy](https://github.com/Baekalfen/PyBoy) (emulator),
[pret/pokered](https://github.com/pret/pokered) (RAM names),
[PokeBench](https://github.com/Biabuyan/pokebench) (task S2).

## How this was made

One person (PI) built ash in about five weeks, with Claude Code as a programming and research
assistant: it wrote much of the code, ran the experiments and drafted the texts. Every number in
this README comes from a run log in this repository or from the lab notebook. The list of changes
is in [CHANGELOG.md](CHANGELOG.md).

The work ran from 2026-11-22 to 2026-12-28. Before 2026-12-21 it was not under version control,
so the git history starts there with a few large commits. The dates below come from the
[lab notebook](docs/LAB_NOTEBOOK.md):

| Date | Step |
|---|---|
| 2026-11-22 | emulator, RAM checks and recorder; first JEPA trained on game frames |
| 2026-11-23 | navigation from one goal screenshot (97–99%), unseen Route 22, Claude plays, Haiku with a pointing tool |
| 2026-11-24 | Route 2 and Viridian Forest recorded, world model retrained, forest task with Claude |
| 2026-11-25 to 12-05 | unseen ground: the eye test and a memory that distrusts the latent |
| 2026-12-21 | first commit, published as ash (v0.1.0) |
| 2026-12-28 | model comparison, ablation, steps-to-goal head, tests and CI (v0.2.0) |

To work on it: `uv sync --group dev`, then `tests/check.sh` (seconds) and
`GBNAV_DEVICE=cpu uv run pytest` (CPU, no ROM needed, the world-model test needs `../eb_jepa`).

## Citation

```bibtex
@software{ash_2026,
  title  = {ash: learned JEPA legs for an LLM agent in a Game Boy RPG},
  author = {PI},
  year   = {2026},
  url    = {https://github.com/otherland223/ash}
}
```

## License and legal

Code: [MIT](LICENSE). The license covers this code only. Pokémon is a trademark of Nintendo,
Creatures and Game Freak. This project is not affiliated with or endorsed by them, and it contains
no game assets. Use a dump of a cartridge you own.
