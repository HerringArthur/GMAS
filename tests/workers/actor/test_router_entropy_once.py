"""Structural guard for the router-entropy regulariser.

The regulariser re-forwards every router row x K candidates twice (probe pass
plus seeded backward). Running it once per inner minibatch made it roughly ten
full sweeps over the router rows per ``update_actor``, which dominated training
time. The default path must therefore compute it once per PPO epoch and replay
the gradient at each optimizer step; only the explicit opt-out
(``router_entropy_once_per_update=False``) may run it inside the mini-batch loop.

This file is pure AST so it runs without torch, ray or a GPU.
"""

import ast
import pathlib

import pytest

ACTOR_SRC = (
    pathlib.Path(__file__).resolve().parents[3]
    / "verl"
    / "workers"
    / "actor"
    / "dp_actor.py"
)


def _update_policy_ast():
    tree = ast.parse(ACTOR_SRC.read_text())
    return next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "update_policy"
    )


def _ancestors(fn, node):
    parent = {}
    for candidate in ast.walk(fn):
        for child in ast.iter_child_nodes(candidate):
            parent[child] = candidate
    path = []
    current = node
    while current is not fn:
        current = parent[current]
        path.append(current)
    return path


def _entropy_calls(fn):
    return [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_router_entropy_step"
    ]


def _in_minibatch_loop(fn, call):
    return any(
        isinstance(node, ast.For) and "dataloader" in ast.unparse(node.iter)
        for node in _ancestors(fn, call)
    )


def test_entropy_runs_once_per_epoch_by_default():
    fn = _update_policy_ast()
    calls = _entropy_calls(fn)
    assert len(calls) == 2, "expected the fast path and the opt-out fallback"

    outside = [call for call in calls if not _in_minibatch_loop(fn, call)]
    assert len(outside) == 1, (
        "exactly one _router_entropy_step call must sit outside the mini-batch "
        "loop; otherwise the regulariser is recomputed per optimizer step again"
    )


def test_default_branch_is_not_the_opt_out():
    fn = _update_policy_ast()
    outside = [call for call in _entropy_calls(fn) if not _in_minibatch_loop(fn, call)]
    assert len(outside) == 1

    guards = [
        ast.unparse(node.test)
        for node in _ancestors(fn, outside[0])
        if isinstance(node, ast.If)
    ]
    assert guards, "the hoisted call must be guarded explicitly"
    assert all("not router_entropy_once" not in guard for guard in guards)


def test_gradient_is_replayed_before_the_optimizer_step():
    fn = _update_policy_ast()
    replay = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_merge_router_entropy_grads"
    ]
    steps = [
        node
        for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_optimizer_step"
    ]
    assert len(replay) == 1 and len(steps) == 1
    assert replay[0].lineno < steps[0].lineno
