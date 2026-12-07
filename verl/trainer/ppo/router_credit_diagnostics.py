"""Driver-side diagnostics for the Router decisions used to compute GRPO credit."""
from collections import Counter, defaultdict
import json
from pathlib import Path


def router_credit_diagnostics(group_index, credit, token_credit, calculation_mask):
    """Count real decisions and their loss-bearing tokens, before adding KL."""
    by_depth = defaultdict(Counter)
    actions = []
    # Copies introduced for worker divisibility share a decision and mask.
    # Reduce the token matrices once, using the actual pre-KL float32 credit.
    valid = calculation_mask != 0
    token_counts = valid.sum(-1).tolist()
    zero_counts = ((token_credit == 0) & valid).sum(-1).tolist()
    for bucket, decisions in group_index["router_groups"].items():
        uid, prefix = bucket
        depth = len(prefix) + 1
        counts = by_depth[depth]
        used_fallback = bucket in credit["router_std_overrides"]
        counts["decisions"] += len(decisions)
        if used_fallback:
            counts["singleton_fallback_decisions"] += len(decisions)
        for unit in decisions.values():
            row = unit["row_indices"][0]
            counts["tokens"] += token_counts[row]
            counts["zero_credit_tokens"] += zero_counts[row]
        for action, stats in credit["router_action_statistics"][bucket].items():
            actions.append(dict(uid=uid, parent_prefix_key=prefix, depth=depth, action=action,
                                count=stats["count"], mean_reward=stats["mean_reward"],
                                singleton_fallback=used_fallback))

    total = Counter()
    for counts in by_depth.values():
        total.update(counts)
    metrics = {}
    scopes = {"router_credit": total}
    scopes.update({f"router_credit/depth_{depth}": counts for depth, counts in by_depth.items()})
    for scope, counts in scopes.items():
        for key in ("decisions", "singleton_fallback_decisions", "tokens", "zero_credit_tokens"):
            metrics[f"{scope}/{key}"] = counts[key]
        if counts["decisions"]:
            metrics[f"{scope}/singleton_fallback_fraction"] = counts["singleton_fallback_decisions"] / counts["decisions"]
        if counts["tokens"]:
            metrics[f"{scope}/zero_credit_token_fraction"] = counts["zero_credit_tokens"] / counts["tokens"]
    return metrics, actions


def write_router_credit_actions(run_dir, step, actions):
    """Write all observed bucket/action pairs, replacing the step on replay."""
    directory = Path(run_dir) / "router_credit"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"step_{step}.jsonl"
    temporary = path.with_suffix(".jsonl.tmp")
    with temporary.open("w", encoding="utf-8") as output:
        for action in actions:
            output.write(json.dumps({"step": step, **action}, ensure_ascii=False) + "\n")
    temporary.replace(path)
