import torch
import triton
from triton import language as tl

from flash_moe.ops.triton import utils


def _omni_router_forward(
    router_logits_x: torch.Tensor,
    router_logits_y: torch.Tensor,
    num_expert_sqrt: int,
    num_experts_per_token: int,
):
    utils.assert_omni_router_fwd_inputs(
        router_logits_x,
        router_logits_y,
        num_expert_sqrt,
        num_experts_per_token,
    )
    



class OmniRouterFunc(torch.autograd.Function):
    @staticmethod
    @utils.ensure_contiguous
    def forward(ctx, router_logits_x, router_logits_y, num_expert_sqrt, num_experts_per_token):
        """
        Args:
            router_logits_x: (batch_size * seq_len, num_expert_sqrt)
            router_logits_y: (batch_size * seq_len, num_expert_sqrt)
            num_expert_sqrt: int
            num_experts_per_token: int

        """

        scores, indices = _omni_router_forward(
            router_logits_x, router_logits_y, num_expert_sqrt, num_experts_per_token
        )
        ctx.save_for_backward(indices)
        ctx.num_expert_sqrt = num_expert_sqrt

        return scores, indices


def triton_omni_router_func(router_logits_x, router_logits_y, num_expert_sqrt, num_experts_per_token):
    return OmniRouterFunc.apply(router_logits_x, router_logits_y, num_expert_sqrt, num_experts_per_token)