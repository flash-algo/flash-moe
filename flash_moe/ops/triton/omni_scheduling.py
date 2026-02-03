from dataclasses import dataclass
import torch
import triton
from triton import language as tl

from flash_moe.ops.utils import ensure_contiguous


@dataclass(frozen=True)
class SchedulingInfo:
    """
    Scheduling information for omni expert kernels.

    Attributes:
        group_token_ids (torch.Tensor): token ids for group rows
        group_expert_ids (torch.Tensor): active expert ids for group rows
        group_routing_weights (torch.Tensor): dense gate matrix for group rows
        group_offsets (torch.Tensor): row segment offsets for group rows
        max_rows_per_group (int): maximum number of rows per group
        group_row_counts (torch.Tensor): number of rows per group
        tail_token_ids (torch.Tensor): token ids for tail pairs
        tail_expert_ids (torch.Tensor): expert ids for tail pairs
        tail_routing_weights (torch.Tensor): routing weights for tail pairs
    """

    # For group pairs
    group_token_ids: torch.Tensor
    group_expert_ids: torch.Tensor
    group_routing_weights: torch.Tensor
    group_offsets: torch.Tensor
    max_rows_per_group: int
    group_row_counts: torch.Tensor

    # For tail pairs
    tail_token_ids: torch.Tensor
    tail_expert_ids: torch.Tensor
    tail_routing_weights: torch.Tensor


def split_group_and_tail_torch(
	G: torch.Tensor,
	Indices: torch.Tensor,
	num_experts: int,
	group_size: int,
):
	"""
    Split (token, expert) pairs into group and tail pairs.

	Args:
		G: (num_tokens, top_k) routing weights
		Indices: (num_tokens, top_k) expert ids
		num_experts: total experts
		group_size: group size for grouping.

	Returns:
		group_token_ids: token ids for group rows
        group_expert_ids: active expert ids for group rows
        group_routing_weights: dense gate matrix for group rows
        group_offsets: row segment offsets for group rows
        max_rows_per_group: int
        group_row_counts: number of rows per group
        tail_token_ids: token ids for tail pairs
        tail_expert_ids: expert ids for tail pairs
        tail_routing_weights: routing weights for tail pairs
	"""
	if group_size <= 0:
		raise ValueError("group_size must be > 0")
	if Indices.shape != G.shape:
		raise ValueError("Indices and G must have the same shape")

	num_tokens, top_k = Indices.shape

	# Flatten inputs
	flat_indices = Indices.reshape(-1)
	flat_g = G.reshape(-1)
	token_ids = torch.arange(num_tokens * top_k, device=Indices.device, dtype=torch.int32) // top_k

	# Active expert compression
	group_expert_ids = torch.unique(flat_indices)
	num_active_experts = group_expert_ids.numel()

	remap = torch.full(
		(num_experts,),
		-1,
		dtype=torch.int32, device=Indices.device
	).scatter_(
		0,
		group_expert_ids,
		torch.arange(num_active_experts, dtype=torch.int32, device=Indices.device),
	)
	expert_comp = remap[flat_indices].to(torch.int32)

	# Grouping
	group_ids = expert_comp // group_size
	local_expert = expert_comp % group_size
	num_groups = (num_active_experts + group_size - 1) // group_size

	# Sort by (group_id, token_id)
	sort_keys = group_ids * num_tokens + token_ids
	perm = torch.argsort(sort_keys)
	sorted_keys = sort_keys[perm]
	sorted_local_expert = local_expert[perm]
	sorted_g = flat_g[perm]

	# Unique rows
	unique_keys, row_idx, row_counts = torch.unique_consecutive(
		sorted_keys, return_inverse=True, return_counts=True
	)
	num_rows = unique_keys.shape[0]

	# Dense rows definition
	dense_row_mask = row_counts == group_size

	# Build dense g matrix
	g_dense = torch.zeros((num_rows, group_size), device=Indices.device, dtype=G.dtype)
	g_dense.view(-1).index_add_(0, row_idx * group_size + sorted_local_expert, sorted_g)

	token_rows = unique_keys % num_tokens
	row_group_ids = unique_keys // num_tokens

	# Group offsets for dense rows only
	dense_row_ids = torch.nonzero(dense_row_mask, as_tuple=False).reshape(-1)
	dense_group_ids = row_group_ids[dense_row_ids]

	# Filter to only groups with dense rows and remap
	unique_dense_groups, inverse_map = torch.unique(dense_group_ids, return_inverse=True)
	num_dense_groups = unique_dense_groups.numel()

    # Filter group_expert_ids to only experts in dense groups
	if num_dense_groups > 0:
		dense_group_mask = torch.zeros(num_groups, dtype=torch.bool, device=Indices.device)
		dense_group_mask[unique_dense_groups] = True
		expert_group_ids = torch.arange(num_active_experts, device=Indices.device, dtype=torch.int64) // group_size
		dense_expert_mask = dense_group_mask[expert_group_ids]
		group_expert_ids = group_expert_ids[dense_expert_mask]
	else:
		group_expert_ids = group_expert_ids[:0]  # empty tensor with same dtype

    # Recompute offsets with remapped group ids
	group_row_counts = torch.bincount(inverse_map, minlength=num_dense_groups) if num_dense_groups > 0 else torch.zeros(0, dtype=torch.int64, device=Indices.device)
	group_offsets = torch.zeros((num_dense_groups + 1,), dtype=torch.int32, device=Indices.device)
	if num_dense_groups > 0:
		group_offsets[1:] = torch.cumsum(group_row_counts, dim=0)
	max_rows_per_group = group_row_counts.max().item() if num_dense_groups > 0 else 0

	# Pack group rows
	group_token_ids = token_rows[dense_row_mask]
	group_routing_weights = g_dense[dense_row_mask]

	# Gather tail pairs
	tail_row_mask = ~dense_row_mask
	tail_pair_mask = tail_row_mask[row_idx]
	tail_perm = perm[tail_pair_mask]
	tail_token_ids = token_ids[tail_perm]
	tail_expert_ids = flat_indices[tail_perm]
	tail_routing_weights = flat_g[tail_perm]

	return SchedulingInfo(
		group_token_ids=group_token_ids,
		group_expert_ids=group_expert_ids,
		group_routing_weights=group_routing_weights,
		group_offsets=group_offsets,
		max_rows_per_group=max_rows_per_group,
		group_row_counts=group_row_counts,
		tail_token_ids=tail_token_ids,
		tail_expert_ids=tail_expert_ids,
		tail_routing_weights=tail_routing_weights,
	)