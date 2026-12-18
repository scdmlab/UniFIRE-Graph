"""Test one-way task messages in the graph from round 10.

Every forward value is identical to TaskRoutes at the same weights. Only
the gradient from the growth readout into its AF and BA conditioning maps
is removed. The shared encoder and the first-arrival objective remain joint.
"""
from routes_v3 import TaskRoutes


def _forward_only(module, args):
    (state,) = args
    return (state.detach(),)


class OneWayRoutes(TaskRoutes):
    def __init__(self, mode):
        super().__init__(mode)
        # The input to link is [p_AF, p_BA, local_max_AF, local_max_BA].
        # The projection parameters still learn from the growth loss.
        self.link.register_forward_pre_hook(_forward_only)
