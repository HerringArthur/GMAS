"""Plan exact causal scoring of action strings without redundant sequences.

Only proper token prefixes need a model evaluation: the logits after prefix
p score *every* possible next token. A maximal proper prefix therefore covers
all its ancestors, even when the target token belongs to another action.
This does not approximate multi-token action probabilities.
"""

from functools import lru_cache


@lru_cache(maxsize=128)
def plan_action_prefixes(candidates):
    """Return representative actions and (path, offset, token, action) queries.

    ``candidates`` is a tuple of token tuples; an empty tuple means unavailable.
    Each action token is queried exactly once at its original causal prefix.
    Representative inputs are complete original actions, so the same causal
    model interface can score them without KV caching or custom attention.
    """
    prefixes = {}
    for action, tokens in enumerate(candidates):
        if tokens:
            prefixes.setdefault(tokens[:-1], action)
    maximal = [
        prefix for prefix in prefixes
        if not any(len(other) > len(prefix) and other[:len(prefix)] == prefix for other in prefixes)
    ]
    representatives = tuple(prefixes[prefix] for prefix in maximal)
    queries = []
    for action, tokens in enumerate(candidates):
        for offset, token in enumerate(tokens):
            prefix = tokens[:offset]
            path = next(i for i, maximum in enumerate(maximal) if maximum[:offset] == prefix and len(maximum) >= offset)
            queries.append((path, offset, token, action))
    return representatives, tuple(queries)


def plan_token_batches(lengths, max_rows, max_tokens, sort_by_length=True):
    """Bound padded tokens; a single oversized sequence is never split.

    Return local indices. Distributed callers pad the *number of calls*, not
    every rank's sequence lengths, so a remote long prompt cannot shrink all
    short local batches. Stable sorting preserves deterministic replay.
    """
    if max_rows <= 0 or max_tokens <= 0:
        raise ValueError("Router entropy microbatch size and token budget must be positive")
    order = sorted(range(len(lengths)), key=lambda i: -lengths[i]) if sort_by_length else range(len(lengths))
    batches, current, longest = [], [], 0
    for index in order:
        proposed = max(longest, lengths[index])
        if current and (len(current) >= max_rows or proposed * (len(current) + 1) > max_tokens):
            batches.append(tuple(current))
            current, longest = [], 0
        current.append(index)
        longest = max(longest, lengths[index])
    if current:
        batches.append(tuple(current))
    return tuple(batches)


@lru_cache(maxsize=128)
def plan_action_tree(candidates):
    """Unique proper-prefix nodes, parents (-1=root), and scoring queries.

    Root is the final prompt/route token. Each node's hidden state represents
    its complete proper prefix; terminal action tokens need no evaluation.
    """
    prefixes = {(): -1}
    tokens, parents, depths, queries = [], [], [], []
    for action, candidate in enumerate(candidates):
        for offset, target in enumerate(candidate):
            prefix = candidate[:offset]
            if prefix not in prefixes:
                prefixes[prefix] = len(tokens)
                tokens.append(prefix[-1])
                parents.append(prefixes[prefix[:-1]])
                depths.append(len(prefix))
            queries.append((prefixes[prefix], target, action))
    return tuple(tokens), tuple(parents), tuple(depths), tuple(queries)


def build_tree_layout(prompt_lengths, trees):
    """Packed attention metadata; branches see only their own ancestors.

    All indices are plain Python data so the causal graph is testable without
    CUDA. A prompt includes the common route tokens and must be nonempty.
    """
    positions, prefix_indices, branch_indices, branch_keys = [], [], [], []
    prefix_cu, branch_cu = [0], [0]
    query_positions, query_tokens, query_actions = [], [], []
    offset = 0
    for row, (length, tree) in enumerate(zip(prompt_lengths, trees)):
        if length <= 0:
            raise ValueError("Router tree needs a nonempty prompt/route prefix")
        tokens, parents, depths, queries = tree
        prefix = list(range(offset, offset + length))
        positions.extend(range(length))
        positions.extend(length + depth - 1 for depth in depths)
        prefix_indices.extend(prefix)
        prefix_cu.append(len(prefix_indices))
        for node in range(len(tokens)):
            branch_indices.append(offset + length + node)
            ancestors, parent = [], node
            while parent >= 0:
                ancestors.append(offset + length + parent)
                parent = parents[parent]
            branch_keys.extend(prefix + ancestors[::-1])
            branch_cu.append(len(branch_keys))
        for node, token, action in queries:
            query_positions.append(offset + length - 1 if node < 0 else offset + length + node)
            query_tokens.append(token)
            query_actions.append((row, action))
        offset += length + len(tokens)
    return dict(positions=positions, prefix_indices=prefix_indices, branch_indices=branch_indices,
                branch_keys=branch_keys, prefix_cu=prefix_cu, branch_cu=branch_cu,
                query_positions=query_positions, query_tokens=query_tokens, query_actions=query_actions,
                total_tokens=offset)
