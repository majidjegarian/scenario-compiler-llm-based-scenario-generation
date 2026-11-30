"""Multi-node supervised fine-tuning of Llama 3.1 8B in plain PyTorch.

  --strategy ddp-lora   LoRA adapters (PEFT, r=8, alpha=16); every GPU holds a full model copy (DDP)
  --strategy fsdp-full  all weights trained, sharded per decoder layer across all GPUs (FSDP)

Launch with torchrun, e.g. fine_tuning/slurm/pytorch_multinode.sbatch:
  torchrun --nnodes 2 --nproc_per_node 4 ... -m fine_tuning.pytorch.train --model <dir> --data xosc_dataset.json
"""

import argparse
import functools
import math
import time
from pathlib import Path

import torch
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.llama.modeling_llama import LlamaDecoderLayer

from fine_tuning.pytorch.dataset import InstructionDataset, load_splits
from fine_tuning.pytorch.dist_utils import is_root, mean_over_ranks, print0, save_model, setup


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="local Hugging Face model directory")
    parser.add_argument("--data", required=True, help="JSON dataset from fine_tuning/build_dataset.py")
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--strategy", choices=["ddp-lora", "fsdp-full"], default="ddp-lora")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-gamma", type=float, help="StepLR decay per epoch, e.g. 0.3")
    parser.add_argument("--scale-optim-params", action="store_true", help="scale lr and Adam betas with the world size")
    parser.add_argument("--batch-size", type=int, default=1, help="per GPU")
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--bf16", action="store_true", help="bf16 mixed precision (FSDP)")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--wandb-project", help="log to Weights & Biases (offline; sync from a login node)")
    parser.add_argument("--wandb-run")
    return parser.parse_args()


def build_model(args, local_rank, device):
    model = AutoModelForCausalLM.from_pretrained(args.model, use_cache=False)
    if args.strategy == "ddp-lora":
        from peft import LoraConfig, TaskType, get_peft_model

        config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.0)
        model = get_peft_model(model, config).to(device)
        return DDP(model, device_ids=[local_rank])
    precision = None
    if args.bf16:
        precision = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16, buffer_dtype=torch.bfloat16)
    wrap = functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={LlamaDecoderLayer})
    return FSDP(model, device_id=local_rank, auto_wrap_policy=wrap, mixed_precision=precision)


def build_optimizer(model, args):
    lr, betas, eps = args.lr, (0.9, 0.999), 1e-8
    if args.scale_optim_params:
        # https://arxiv.org/abs/2205.10287
        world = torch.distributed.get_world_size()
        lr *= math.sqrt(world)
        betas = tuple(1 - world * (1 - b) for b in betas)
        eps /= math.sqrt(world)
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=lr, betas=betas, eps=eps)


def loader(dataset, args, shuffle):
    sampler = DistributedSampler(dataset, shuffle=shuffle, seed=args.seed)
    # drop_last keeps the number of steps equal on all ranks.
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=shuffle,
    )


def to_device(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


def evaluate(model, data, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in data:
            total += model(**to_device(batch, device)).loss.item()
    return mean_over_ranks(total / max(len(data), 1), device)


def train_epoch(model, data, optimizer, device):
    model.train()
    total = 0.0
    for batch in data:
        optimizer.zero_grad(set_to_none=True)
        loss = model(**to_device(batch, device)).loss
        loss.backward()
        optimizer.step()
        total += loss.item()
    return mean_over_ranks(total / max(len(data), 1), device)


def main():
    args = parse_args()
    local_rank, _, device = setup()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    splits = load_splits(args.data, args.seed)
    train_data = loader(InstructionDataset(splits["train"], tokenizer, args.max_length), args, shuffle=True)
    val_data = loader(InstructionDataset(splits["validation"], tokenizer, args.max_length), args, shuffle=False)
    test_data = loader(InstructionDataset(splits["test"], tokenizer, args.max_length), args, shuffle=False)
    print0({name: len(split) for name, split in splits.items()})

    model = build_model(args, local_rank, device)
    optimizer = build_optimizer(model, args)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=args.lr_gamma) if args.lr_gamma else None

    wandb = None
    if args.wandb_project and is_root():
        import wandb

        wandb.init(project=args.wandb_project, name=args.wandb_run, mode="offline", config=vars(args))

    output = Path(args.output_dir)
    best = float("inf")
    print0(f"validation loss before training: {evaluate(model, val_data, device):.5f}")
    start = time.perf_counter()
    for epoch in range(args.epochs):
        train_data.sampler.set_epoch(epoch)
        train_loss = train_epoch(model, train_data, optimizer, device)
        val_loss = evaluate(model, val_data, device)
        lr = optimizer.param_groups[0]["lr"]
        print0(f"[{epoch + 1}/{args.epochs}] train loss {train_loss:.5f}  validation loss {val_loss:.5f}")
        if wandb:
            wandb.log({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "learning_rate": lr})
        if val_loss < best:
            best = val_loss
            save_model(model, output / "model-best")
        if scheduler:
            scheduler.step()

    print0(f"training took {time.perf_counter() - start:.0f} s")
    test_loss = evaluate(model, test_data, device)
    print0(f"test loss: {test_loss:.5f}")
    if wandb:
        wandb.log({"test_loss": test_loss})
        wandb.finish()
    save_model(model, output / "model-final")
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
