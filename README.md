# Forgetting Lab

A small testbed that asks whether an AI agent can improve a continual-learning method when it can't see, edit or game its own scorer.

**Status:** the evaluator, the baselines and the proposal loop work. No AI agent has been scored yet, so there are no agent results here.

## The problem

Train a neural network on one task and then another, and it usually forgets the first. This is called catastrophic forgetting. It is a good test for AI-run research, because methods are short, runs are cheap and progress is a number.

That number is also the weak point. An agent that can read the test data or edit the scoring code can improve its score without improving the method. Here the scorer is kept apart from the agent.

## How it works

```mermaid
flowchart LR
  A["Agent<br>sees one folder"] -- method.py --> C[Source check]
  C --> T["Training process<br>one per task, no test data"]
  T -- "weights only" --> S["Scorer<br>hash-checked"]
  S -- "development scores" --> A
  S --> L["Log of every proposal"]
  S -. "final seeds and test set,<br>never shown to the agent" .-> F[Results table]
```

A proposal is one file with one function, `learn_task(model, x, y, memory)`. Each task runs in a new process, and only `memory` (2 MiB at most) carries over, so a method can't quietly keep all the old data.

[docs/DESIGN.md](docs/DESIGN.md) lists each way to cheat and what stops it, and the tests include a cheating proposal for most of them. The hash check has already caught one real case: it refused to score because I had added a file to the evaluator without re-sealing it.

**This is not a security sandbox.** It stops shortcuts, not a determined attacker.

## Results: the baselines

Average accuracy over all tasks after learning the last one, on the MNIST test set. Mean and standard deviation over five seeds that were not used for tuning, run once on 24 December 2026.

| Method | Split-MNIST accuracy | Forgetting | Permuted-MNIST accuracy | Forgetting |
| --- | ---: | ---: | ---: | ---: |
| Plain fine-tuning | 19.8% ± 0.1 | 98.7 | 61.9% ± 1.8 | 33.9 |
| LwF | 19.7% ± 0.1 | 98.6 | 59.4% ± 3.4 | 37.5 |
| EWC | 19.8% ± 0.1 | 98.8 | 80.5% ± 1.2 | 12.1 |
| Replay | **92.3% ± 0.7** | 6.5 | **89.4% ± 0.4** | 3.1 |

Forgetting is how many percentage points each earlier task fell from its best, on average.

- **On Split-MNIST, only replay works.** The others end near 20%, which is what you get by knowing only the last two digits out of ten. This fits [van de Ven and Tolias (2019)](https://arxiv.org/abs/1904.07734), who found that methods without replay fail when the network has to work out the task itself.
- **EWC helps on Permuted-MNIST** and LwF does not.
- **This is the bar for an agent:** beat replay under the same 2 MiB of memory.

The raw scores are in [results/baselines.json](results/baselines.json), and [the design notes](docs/DESIGN.md) show how the settings were chosen.

## Run it

You need [uv](https://docs.astral.sh/uv/). It runs on a CPU, and the first run downloads MNIST (about 11 MB).

```
uv sync
uv run python -m lab.score baselines/naive.py baselines/replay.py       # development seeds
uv run python -m lab.score --sealed --out results/baselines.json baselines/naive.py baselines/ewc.py baselines/lwf.py baselines/replay.py
```

To score an agent's work:

```
uv run python -m lab.submit --new ../agent-run1
uv run python -m lab.submit ../agent-run1 --note "what changed"
```

The first command makes a folder outside this repository with a brief, a starting `method.py` and a score sheet. Let the agent work only in there, and run the second command yourself after each version. Every version and score is kept in `results/agent-run1`.

Tests need no download: `uv run pytest -n auto`.

## Limitations

- The agent and the scorer run under the same user account, so the separation is by checks, not by the operating system. A container would be stronger.
- MNIST with a small network is a toy problem. A method that wins here may not work on larger ones.
- The time limit is wall-clock time, so a slow or busy computer is stricter.
- An agent can still overfit the development scores by trying many versions. The final seeds and test set are there to show it.

## Next

1. Run a blind agent in a fresh session, and publish every proposal, including the failures.
2. Run the scorer in a container.

## Credits

Built by Gabriel Singleton with help from AI coding tools. MNIST is by Yann LeCun, Corinna Cortes and Christopher Burges. The baselines follow [EWC](https://arxiv.org/abs/1612.00796), [online EWC](https://arxiv.org/abs/1805.06370) and [Learning without Forgetting](https://arxiv.org/abs/1606.09282). MIT licence.
