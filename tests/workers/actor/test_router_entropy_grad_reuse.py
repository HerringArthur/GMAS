"""Unit tests for the router-entropy gradient snapshot/replay helpers.

The regulariser is differentiated once per PPO epoch; its gradient is then
added back at every optimizer step. These tests pin the two properties that
make that safe: the snapshot is an independent copy, and replaying it never
aliases the caller's tensors.
"""

import torch

from verl.workers.actor.dp_actor import DataParallelPPOActor


def _make_actor():
    actor = object.__new__(DataParallelPPOActor)
    actor.actor_module = torch.nn.Sequential(
        torch.nn.Linear(4, 4, bias=True),
        torch.nn.Linear(4, 2, bias=False),
    )
    return actor


def _fill_grads(actor, value):
    for param in actor.actor_module.parameters():
        param.grad = torch.full_like(param, value)


def test_snapshot_is_an_independent_copy():
    actor = _make_actor()
    _fill_grads(actor, 1.0)

    snapshot = actor._snapshot_param_grads()
    for param in actor.actor_module.parameters():
        param.grad.fill_(0.0)

    assert snapshot
    assert all(torch.all(grad == 1.0) for _, grad in snapshot)


def test_snapshot_skips_parameters_without_a_grad():
    actor = _make_actor()
    params = list(actor.actor_module.parameters())
    params[0].grad = torch.ones_like(params[0])

    snapshot = actor._snapshot_param_grads()

    assert len(snapshot) == 1
    assert snapshot[0][0] is params[0]


def test_snapshot_skips_frozen_parameters():
    actor = _make_actor()
    _fill_grads(actor, 1.0)
    frozen = list(actor.actor_module.parameters())[0]
    frozen.requires_grad_(False)

    snapshot = actor._snapshot_param_grads()

    assert frozen not in [param for param, _ in snapshot]


def test_accumulate_adds_onto_existing_gradients():
    actor = _make_actor()
    _fill_grads(actor, 1.0)
    snapshot = actor._snapshot_param_grads()
    for param in actor.actor_module.parameters():
        param.grad.zero_()

    actor._accumulate_param_grads(snapshot)

    assert all(
        torch.all(param.grad == 1.0) for param in actor.actor_module.parameters()
    )


def test_accumulate_creates_gradients_that_are_missing():
    actor = _make_actor()
    _fill_grads(actor, 2.0)
    snapshot = actor._snapshot_param_grads()
    for param in actor.actor_module.parameters():
        param.grad = None

    actor._accumulate_param_grads(snapshot)

    assert all(
        param.grad is not None and torch.all(param.grad == 2.0)
        for param in actor.actor_module.parameters()
    )


def test_clip_gradients_returns_the_preclip_norm_and_scales():
    actor = _make_actor()
    _fill_grads(actor, 1.0)
    total = sum(float(param.grad.norm() ** 2) for param in actor.actor_module.parameters()) ** 0.5

    returned = float(actor._clip_gradients(0.1))
    clipped = sum(float(param.grad.norm() ** 2) for param in actor.actor_module.parameters()) ** 0.5

    assert abs(returned - total) < 1e-4
    assert clipped <= 0.1 + 1e-5


def test_entropy_budget_bounds_the_regulariser_gradient():
    actor = _make_actor()
    actor.config = {"router_entropy_grad_clip": 0.1}
    _fill_grads(actor, 1.0)

    metrics = {}
    actor._clip_router_entropy_grads(metrics, "wg")

    clipped = sum(float(param.grad.norm() ** 2) for param in actor.actor_module.parameters()) ** 0.5
    assert clipped <= 0.1 + 1e-5
    assert "actor/wg/router_entropy_grad_norm" in metrics


def test_entropy_budget_can_be_disabled():
    actor = _make_actor()
    actor.config = {"router_entropy_grad_clip": 0.0}
    _fill_grads(actor, 1.0)
    before = sum(float(param.grad.norm() ** 2) for param in actor.actor_module.parameters()) ** 0.5

    actor._clip_router_entropy_grads({}, "wg")

    after = sum(float(param.grad.norm() ** 2) for param in actor.actor_module.parameters()) ** 0.5
    assert abs(after - before) < 1e-6


def test_replay_does_not_alias_the_snapshot():
    actor = _make_actor()
    _fill_grads(actor, 1.0)
    snapshot = actor._snapshot_param_grads()
    for param in actor.actor_module.parameters():
        param.grad = None

    actor._accumulate_param_grads(snapshot)
    for param in actor.actor_module.parameters():
        param.grad.mul_(10.0)

    assert all(torch.all(grad == 1.0) for _, grad in snapshot)
