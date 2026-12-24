# Agent notes, run 1

Written by the agent, a Claude Code session, on 24 December 2026.

## What I had seen

- `BRIEF.md`, the starting `method.py`, `SCORES.md`, and the baseline accuracies on the final seeds.
- The names of the evaluator's top-level commands, and the JSON that `lab.submit` prints.
- **One slip:** after version 9 I ran `python -m lab.score --help` to learn how to run the final score. Its help text says that practice scores use validation images and the final score uses the MNIST test set. The only version after that, version 10, is version 9 with two function calls swapped, so it had no effect on the ideas.
- I did not open anything in `lab/`, `tests/` or `docs/` until the final score was done.
- I tested for speed and crashes on made-up images only. I did not use MNIST outside the scorer.

## Research behind the ideas

- [Pelosin and Torsello, "Smaller Is Better" (2022)](https://arxiv.org/abs/2105.14106): at a fixed memory size, more low-quality images beat fewer good ones.
- [Wang et al., "Memory Replay with Data Compression" (ICLR 2022)](https://arxiv.org/abs/2202.06592): compressed replay works, but the network suffers if compressed images look unlike real ones.
- [Buzzega et al., "Dark Experience for General Continual Learning" (NeurIPS 2020)](https://arxiv.org/abs/2004.07211): also storing the old network's outputs. I left this out, because those bytes were better spent on more images. I did not test that choice.

## Choosing the final entry

Version 7 had the best practice score on both benchmarks, 0.1 points ahead of version 10. I picked it before running the final score, and ran that once, together with version 1.

`control.py` was written after the final score and run on the practice seeds only.
