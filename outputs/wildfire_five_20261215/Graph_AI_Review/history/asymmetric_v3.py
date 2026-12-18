"""Protect BA conditioning while allowing the AF head to learn from growth.

Unlike AF, the BA head already receives a direct gradient through the first
arrival term of the loss. Stop only the second path through BA as a growth
input. Neither the predictions nor the forecast losses are detached.
"""
import torch

from routes_v3 import TaskRoutes


def _condition(module, args):
    (state,) = args
    active, burned, near_active, near_burned = state.split(1, 1)
    return (torch.cat((active, burned.detach(), near_active, near_burned.detach()), 1),)


class AsymmetricRoutes(TaskRoutes):
    def __init__(self, mode):
        super().__init__(mode)
        self.link.register_forward_pre_hook(_condition)
