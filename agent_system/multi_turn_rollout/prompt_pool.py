"""Question selection on the trainer process, before rollout replication."""
import hashlib
from collections import deque
from copy import deepcopy
from itertools import chain

import numpy as np


class TrainingBatchLookahead:
    """Read reserves and primary batches from one sampler pass over the epoch."""

    def __init__(self, loader, *, checkpointing):
        self.loader = loader
        self.source = iter(loader)
        self.pending = deque()
        self.checkpointing = checkpointing
        self.exhausted = False

    def __iter__(self):
        while self.pending or not self.exhausted:
            if self.pending:
                batch, _ = self.pending.popleft()
            else:
                batch = next(self.source, None)
                if batch is None:
                    self.exhausted = True
                    return
            yield batch

    def upcoming(self):
        for batch, _ in self.pending:
            yield batch
        while not self.exhausted:
            # A checkpoint must resume at the next primary batch, even if its
            # rows have already appeared as reserves. Keep the loader's native
            # state before each buffered batch so data.pt needs no new format.
            before = deepcopy(self.loader.state_dict()) if self.checkpointing else None
            batch = next(self.source, None)
            if batch is None:
                self.exhausted = True
                return
            self.pending.append((batch, before))
            yield batch

    def state_dict(self):
        if self.pending:
            return self.pending[0][1]
        return self.loader.state_dict()


def question_key(batch, index):
    # In the math/search environments the question is supplied on reset. The
    # tokenized system prompt alone can be identical for the entire dataset.
    kwargs = batch.non_tensor_batch.get("env_kwargs")
    if kwargs is not None and "question" in kwargs[index]:
        data = b"question:" + kwargs[index]["question"].strip().encode()
    else:
        ids = batch.non_tensor_batch["raw_prompt_ids"][index]
        data = b"tokens:" + np.asarray(ids, dtype="<i8").tobytes()
    return hashlib.sha256(data).digest()


class QuestionDifficulty:
    def __init__(self):
        # Signed streak: positive for all correct, negative for all wrong.
        self.streaks = {}
        self.cooldown = set()

    def eligible(self, key, rng):
        if key in self.cooldown:
            self.cooldown.remove(key)
            return False
        return self.streaks.get(key, 0) > -3 or rng.random() < 0.5

    def observe(self, keys, flags):
        for key, group in zip(keys, np.asarray(flags).reshape(len(keys), -1)):
            streak = self.streaks.get(key, 0)
            if group.all():
                self.streaks[key] = min(2, max(0, streak) + 1)
                if self.streaks[key] == 2:
                    self.cooldown.add(key)
            elif not group.any():
                self.streaks[key] = max(-3, min(0, streak) - 1)
            else:
                self.streaks.pop(key, None)


def prompt_rounds(first_batch, reserves, difficulty, rng, size, budget):
    """Yield distinct unrepeated questions, reading reserve batches on demand."""
    seen = set()
    parts, keys = [], []
    deferred = None
    yielded = False
    for batch in chain((first_batch,), reserves):
        indices = []
        for index in range(len(batch)):
            key = question_key(batch, index)
            if key in seen:
                continue
            seen.add(key)
            if difficulty.eligible(key, rng):
                indices.append(index)
                keys.append(key)
            elif deferred is None or (difficulty.streaks[key] < 0 and difficulty.streaks[deferred[2]] > 0):
                # If all candidates are deferred, prefer revisiting a hard one.
                deferred = (batch, index, key)
            if len(keys) == size:
                parts.append(batch.select_idxs(indices))
                yield (parts[0] if len(parts) == 1 else type(batch).concat(parts)), keys
                yielded = True
                parts, keys, indices = [], [], []
            if len(seen) == budget:
                break
        if indices:
            parts.append(batch.select_idxs(indices))
        if len(seen) == budget:
            break
    if keys:
        yield (parts[0] if len(parts) == 1 else type(first_batch).concat(parts)), keys
    elif not yielded and deferred is not None:
        # A tiny pool can consist entirely of deferred questions. Revisit one
        # rather than creating an empty training update.
        batch, index, key = deferred
        yield batch.select_idxs([index]), [key]
