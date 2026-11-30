"""Helpers for multi-node training launched with torchrun."""

import os

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, StateDictType
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


def setup():
    """Join the process group; return (local_rank, rank, device)."""
    # Gloo for CPU tensors (FSDP state-dict gathering), NCCL for GPU communication.
    dist.init_process_group(backend="cpu:gloo,cuda:nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.manual_seed(1000 + rank)
    return local_rank, rank, device


def is_root():
    return dist.get_rank() == 0


def print0(*args, **kwargs):
    if is_root():
        print(*args, **kwargs, flush=True)


def mean_over_ranks(value, device):
    tensor = torch.tensor(float(value), device=device)
    dist.all_reduce(tensor, op=dist.ReduceOp.AVG)
    return tensor.item()


def save_model(model, path):
    """Save in Hugging Face format. Must be called on every rank (FSDP gathers the shards)."""
    if isinstance(model, FSDP):
        policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, policy):
            state = model.state_dict()
        if is_root():
            model.module.save_pretrained(path, state_dict=state, safe_serialization=True)
    elif is_root():
        # DDP around a PEFT model: only the LoRA adapter is written.
        model.module.save_pretrained(path, safe_serialization=True)
    dist.barrier()
