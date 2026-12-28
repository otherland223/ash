# Changes

Newest first. Versions follow [Semantic Versioning](https://semver.org). Each version has a
[release](https://github.com/otherland1312/ash/releases) with these notes.

## 0.2.0, 2026-12-28

New: a model comparison on the forest task. Haiku, Sonnet and Opus play with no help, with the
named places as text, and with the learned legs. Sonnet and Opus succeed without legs for about
$0.50 a run. With legs they need 4 to 7 times less, and Haiku with legs succeeds for $0.003.
New: an ablation of the legs. It counts where each move comes from (`TopoPlanner.src`) and can
swap the world model's MPC for random buttons (`topo*-k5+blind`).
New: a learned steps-to-goal head (`scripts/train_dist.py`, `scripts/train_dist_pred.py`) and the
MPC costs `steps` and `mix`. Alone, MPC with this head reaches 45% instead of 30%.
New: mode `hints` in `scripts/claude_play.py`: the place list without a navigator.
New: tests that run on the CPU without the ROM, CI on every push, and releases from tags.
Fixed: the README said that RAM is read only for training and scoring. The harness also reads it
as a referee during play: arrival, battles, text boxes. Claude and the legs never see it.
Fixed: prices for Sonnet 5.6 and Opus 5.6, which counted as $0.
Changed: a new README with the comparison, the ablation and a figure.

## 0.1.0, 2026-12-21

New: first public version. JEPA world model, topological memory with door context and replay,
Claude harness with `press`, `go_to` and `walk_to`, and the forest task, where Haiku with the
legs succeeds in 5 of 5 runs.
