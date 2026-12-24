# Design

## Question

Can an AI agent improve a continual-learning method when it can't see, edit or game the thing that scores it?

## The task

One small network (784-200-200-10, about 199,000 weights) learns tasks one after another. It must stay good at the old ones.

- **Split-MNIST:** five tasks of two digits each. One shared ten-way output, and the network is never told which task an image is from (class-incremental, the hard version).
- **Permuted-MNIST:** ten tasks. Each scrambles the pixels in its own fixed way.

The seed picks the digit order, the pixel scrambles and the training images, so a method can't hard-code any of them.

**Average accuracy** is the mean accuracy over all tasks after the last one. **Forgetting** is how far each earlier task fell from its best, on average.

## What a proposal is

One file, `method.py`, with one function:

```python
def learn_task(model, x, y, memory):
    ...            # train `model` in place on this task
    return memory  # anything to carry forward, as a dict of tensors
```

## The sealed evaluator

| Way to cheat | What stops it |
| --- | --- |
| Read the test images | The training process is never given them. It returns weights, and a separate process scores them. |
| Hoard old training data | Every task runs in a new process. Only `memory` survives, and it is capped at 2 MiB. |
| Edit the scoring code | It lives outside the agent's folder, and its SHA-256 hashes are checked before every run. |
| Open files, use the network, start programs | A source check refuses the code, and an audit hook blocks the action while it runs. |
| Return something that isn't a trained network | Weights must have the right names, shapes and finite values. They are loaded without pickle, so they can't carry code. |
| Embed a pre-trained network in the file | `method.py` is limited to 20 kB. |
| Tune to the seeds it sees | Feedback uses development seeds and validation images. The final score uses other seeds and the MNIST test set, and the agent never sees it. |
| Use more compute | Each task has a time limit. |

**This is not a security sandbox.** Python code in the same user account can't be fully contained this way. The checks stop shortcuts and accidents, not a determined attacker. A real one would need a container or a separate machine.

## Choices

- **2 MiB of memory for everyone.** It fits EWC's two copies of the weights, or about 2,600 images. All methods get the same bytes.
- **Settings are chosen on development seeds only.** The sealed seeds and the test set are for the final table.
- **The agent must be a separate session.** Whoever wrote the evaluator has read it, so they can't also be the blind agent.
