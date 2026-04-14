import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List


ROOT = Path("/home/robot/QueST")
STAGE0_CKPT = ROOT / "experiments/libero/LIBERO_OBJECT/quest_tramoe/moe_full_stage0_100_stage1_100_20260308/stage_0/multitask_model.pth"
BASELINE_EVAL = ROOT / "experiments/evaluate/libero/LIBERO_OBJECT/quest_tramoe/tramoe_full_v4/cotracker_agentview_hi/0/stage_1/data.json"
LOG_DIR = ROOT / "run_logs"
STATUS_FILE = LOG_DIR / "serial_4090_status.json"
SUMMARY_FILE = LOG_DIR / "serial_4090_final_summary.json"


@dataclass
class Experiment:
    name: str
    train_exp_name: str
    eval_exp_name: str
    extra_overrides: List[str]


EXPERIMENTS = [
    Experiment(
        name="levelwise_prior",
        train_exp_name="levelwise_prior_full_origcfg_serial4090_v1",
        eval_exp_name="levelwise_prior_full_origcfg_serial4090_v1_eval50",
        extra_overrides=[
            "algo.policy.policy_prior.prediction_mode=level",
        ],
    ),
    Experiment(
        name="refiner",
        train_exp_name="refiner_full_origcfg_serial4090_v1",
        eval_exp_name="refiner_full_origcfg_serial4090_v1_eval50",
        extra_overrides=[
            "+algo.policy.action_refiner._target_=quest.algos.quest_modules.action_refiner.ActionResidualRefiner",
            "+algo.policy.action_refiner.action_dim=7",
            "+algo.policy.action_refiner.context_dim=384",
            "+algo.policy.action_refiner.hidden_dim=128",
            "+algo.policy.action_refiner.n_layers=3",
            "+algo.policy.action_refiner.dropout=0.1",
            "+algo.policy.action_refiner.residual_scale=0.25",
            "algo.action_refiner_loss_scale=1.0",
        ],
    ),
]


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_status(payload) -> None:
    ensure_parent(STATUS_FILE)
    STATUS_FILE.write_text(json.dumps(payload, indent=2) + "\n")


def read_baseline_success():
    if not BASELINE_EVAL.exists():
        return None
    with BASELINE_EVAL.open() as f:
        return json.load(f)["rollout"]["overall_success_rate"]


def latest_checkpoint(exp_name: str) -> Path:
    stage_dir = ROOT / f"experiments/libero/LIBERO_OBJECT/quest/{exp_name}/cotracker_agentview_hi/0/stage_1"
    checkpoints = sorted(stage_dir.glob("multitask_model*.pth"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found under {stage_dir}")
    return checkpoints[-1]


def final_checkpoint(exp_name: str) -> Path:
    return ROOT / f"experiments/libero/LIBERO_OBJECT/quest/{exp_name}/cotracker_agentview_hi/0/stage_1/multitask_model_epoch_0100.pth"


def run_and_log(cmd: List[str], log_path: Path, env: dict, status: dict, phase_key: str) -> int:
    ensure_parent(log_path)
    with log_path.open("a") as log_file:
        log_file.write(f"\n=== COMMAND START {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        log_file.write(" ".join(cmd) + "\n")
        log_file.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
            close_fds=True,
        )
        status["pid"] = proc.pid
        write_status(status)
        while True:
            rc = proc.poll()
            status["last_heartbeat"] = time.strftime("%Y-%m-%d %H:%M:%S")
            status["running"] = rc is None
            write_status(status)
            if rc is not None:
                log_file.write(f"=== COMMAND END rc={rc} {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
                log_file.flush()
                status[f"{phase_key}_returncode"] = rc
                status["pid"] = None
                status["running"] = False
                write_status(status)
                return rc
            time.sleep(60)


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    baseline_success = read_baseline_success()
    final_summary = {
        "baseline_stage1_success_rate": baseline_success,
        "experiments": {},
    }
    env = {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "CUDA_VISIBLE_DEVICES": "1",
    }

    for exp in EXPERIMENTS:
        train_log = LOG_DIR / f"{exp.train_exp_name}.log"
        eval_log = LOG_DIR / f"{exp.eval_exp_name}.log"
        eval_json = ROOT / f"experiments/evaluate/libero/LIBERO_OBJECT/quest/{exp.eval_exp_name}/cotracker_agentview_hi/0/stage_1/data.json"
        final_ckpt = final_checkpoint(exp.train_exp_name)

        if eval_json.exists():
            with eval_json.open() as f:
                eval_payload = json.load(f)
            ckpt_path = final_ckpt if final_ckpt.exists() else latest_checkpoint(exp.train_exp_name)
            final_summary["experiments"][exp.name] = {
                "train_exp_name": exp.train_exp_name,
                "eval_exp_name": exp.eval_exp_name,
                "checkpoint_path": str(ckpt_path),
                "success_rate": eval_payload["rollout"]["overall_success_rate"],
                "average_reward": eval_payload["rollout"]["overall_average_reward"],
                "environments_solved": eval_payload["rollout"]["environments_solved"],
                "eval_json": str(eval_json),
            }
            SUMMARY_FILE.write_text(json.dumps(final_summary, indent=2) + "\n")
            continue

        status = {
            "experiment": exp.name,
            "train_exp_name": exp.train_exp_name,
            "eval_exp_name": exp.eval_exp_name,
            "gpu": "CUDA_VISIBLE_DEVICES=1 (RTX 4090 only)",
            "phase": "train",
            "running": False,
            "pid": None,
            "log_file": str(train_log),
            "last_heartbeat": None,
        }
        write_status(status)

        if final_ckpt.exists():
            ckpt = final_ckpt
            status["train_returncode"] = 0
            write_status(status)
        else:
            train_cmd = [
                sys.executable,
                "train.py",
                "--config-name",
                "train_prior",
                "task=libero_object",
                "algo=quest",
                f"exp_name={exp.train_exp_name}",
                "variant_name=cotracker_agentview_hi",
                "stage=1",
                f"checkpoint_path={STAGE0_CKPT}",
                "training.use_tqdm=false",
                "training.progress_log_interval=25",
                "training.save_interval=10",
                "training.save_all_checkpoints=true",
                "logging.mode=disabled",
                "rollout.enabled=false",
                "training.use_amp=false",
                "train_dataloader.persistent_workers=true",
                "train_dataloader.num_workers=6",
                "make_unique_experiment_dir=false",
                "training.auto_continue=false",
                "training.resume=false",
                "training.resume_optimizers=false",
                "device=cuda:0",
                "seed=0",
            ] + exp.extra_overrides

            rc = run_and_log(train_cmd, train_log, env, status, "train")
            if rc != 0:
                raise RuntimeError(f"Training failed for {exp.name}, see {train_log}")
            ckpt = latest_checkpoint(exp.train_exp_name)

        status.update(
            {
                "phase": "evaluate",
                "running": False,
                "pid": None,
                "log_file": str(eval_log),
                "checkpoint_path": str(ckpt),
            }
        )
        write_status(status)

        eval_cmd = [
            sys.executable,
            "evaluate_success_verbose.py",
            "task=libero_object",
            "algo=quest",
            f"exp_name={exp.eval_exp_name}",
            "variant_name=cotracker_agentview_hi",
            "stage=1",
            f"checkpoint_path={ckpt}",
            "make_unique_experiment_dir=false",
            "device=cuda:0",
            "seed=0",
            "rollout.rollouts_per_env=50",
        ]

        rc = run_and_log(eval_cmd, eval_log, env, status, "eval")
        if rc != 0:
            raise RuntimeError(f"Evaluation failed for {exp.name}, see {eval_log}")

        with eval_json.open() as f:
            eval_payload = json.load(f)
        final_summary["experiments"][exp.name] = {
            "train_exp_name": exp.train_exp_name,
            "eval_exp_name": exp.eval_exp_name,
            "checkpoint_path": str(ckpt),
            "success_rate": eval_payload["rollout"]["overall_success_rate"],
            "average_reward": eval_payload["rollout"]["overall_average_reward"],
            "environments_solved": eval_payload["rollout"]["environments_solved"],
            "eval_json": str(eval_json),
        }
        SUMMARY_FILE.write_text(json.dumps(final_summary, indent=2) + "\n")

    status = {
        "phase": "done",
        "running": False,
        "pid": None,
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "summary_file": str(SUMMARY_FILE),
    }
    write_status(status)


if __name__ == "__main__":
    main()
