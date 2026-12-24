"""The rules every method is scored under. Changing any of these changes the experiment."""

LAYERS = (784, 200, 200, 10)
MEMORY_BYTES = 2 * 1024 * 1024
SOURCE_BYTES = 20_000
TASK_SECONDS = 90

TRAIN_IMAGES = 10_000  # per task
PERMUTED_TASKS = 10

# The agent gets feedback on these, scored on validation images.
DEV_SEEDS = (0, 1, 2)
# The final table uses these, scored on the MNIST test set.
SEALED_SEEDS = (101, 102, 103, 104, 105)
