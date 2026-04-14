import argparse
import copy
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf
import torch

import quest.utils.utils as utils


def convert_checkpoint(
    input_checkpoint: Path,
    output_checkpoint: Path,
    *,
    shared_basis_rank: int,
    shared_basis_ortho_weight: float,
    shared_basis_scale_weight: float,
    freeze_expert_skeleton: bool,
    freeze_base: bool,
):
    state = utils.load_state(str(input_checkpoint))
    cfg = OmegaConf.create(copy.deepcopy(state["config"]))
    policy_prior_cfg = cfg["algo"]["policy"]["policy_prior"]
    policy_prior_cfg["head_type"] = "router_moe_shared_basis"
    policy_prior_cfg["shared_basis_rank"] = int(shared_basis_rank)
    policy_prior_cfg["shared_basis_ortho_weight"] = float(shared_basis_ortho_weight)
    policy_prior_cfg["shared_basis_scale_weight"] = float(shared_basis_scale_weight)
    policy_prior_cfg["shared_basis_freeze_expert_skeleton"] = bool(freeze_expert_skeleton)
    policy_prior_cfg["shared_basis_freeze_base"] = bool(freeze_base)

    model = instantiate(cfg["algo"]["policy"], shape_meta=cfg["task"]["shape_meta"])
    utils.soft_load_state_dict(model, state["model"])

    if model.policy_prior.is_levelwise:
        level_heads = model.policy_prior.level_heads
        for level_idx, head in enumerate(level_heads):
            weights = []
            biases = []
            for expert_idx in range(head.num_experts):
                weight_key = f"policy_prior.level_heads.{level_idx}.experts.{expert_idx}.1.weight"
                bias_key = f"policy_prior.level_heads.{level_idx}.experts.{expert_idx}.1.bias"
                weights.append(state["model"][weight_key])
                biases.append(state["model"][bias_key])
            with torch.no_grad():
                head.expert_weight.copy_(torch.stack(weights, dim=0))
                head.expert_bias.copy_(torch.stack(biases, dim=0))
                head.expert_scales.zero_()
    else:
        head = model.policy_prior.head
        weights = []
        biases = []
        for expert_idx in range(head.num_experts):
            weight_key = f"policy_prior.head.experts.{expert_idx}.1.weight"
            bias_key = f"policy_prior.head.experts.{expert_idx}.1.bias"
            weights.append(state["model"][weight_key])
            biases.append(state["model"][bias_key])
        with torch.no_grad():
            head.expert_weight.copy_(torch.stack(weights, dim=0))
            head.expert_bias.copy_(torch.stack(biases, dim=0))
            head.expert_scales.zero_()

    save_state = copy.deepcopy(state)
    save_state["model"] = model
    save_state["config"] = OmegaConf.to_container(cfg, resolve=True)
    output_checkpoint.parent.mkdir(parents=True, exist_ok=True)
    utils.save_state(save_state, str(output_checkpoint))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-checkpoint", required=True)
    parser.add_argument("--output-checkpoint", required=True)
    parser.add_argument("--shared-basis-rank", type=int, default=8)
    parser.add_argument("--shared-basis-ortho-weight", type=float, default=0.01)
    parser.add_argument("--shared-basis-scale-weight", type=float, default=0.001)
    parser.add_argument("--freeze-expert-skeleton", action="store_true")
    parser.add_argument("--freeze-base", action="store_true")
    args = parser.parse_args()

    convert_checkpoint(
        Path(args.input_checkpoint),
        Path(args.output_checkpoint),
        shared_basis_rank=args.shared_basis_rank,
        shared_basis_ortho_weight=args.shared_basis_ortho_weight,
        shared_basis_scale_weight=args.shared_basis_scale_weight,
        freeze_expert_skeleton=args.freeze_expert_skeleton,
        freeze_base=args.freeze_base,
    )
    print(f"saved converted checkpoint to {args.output_checkpoint}")


if __name__ == "__main__":
    main()
