import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path("/home/robot/QueST")
STAGE0_CKPT = ROOT / "experiments/libero/LIBERO_OBJECT/quest_tramoe/moe_full_stage0_100_stage1_100_20260308/stage_0/multitask_model.pth"
TRAIN_EXP = "levelwise_refiner_full_origcfg_serial4090_v1"
EVAL_EXP = "levelwise_refiner_full_origcfg_serial4090_v1_eval50"
LOG_DIR = ROOT / "run_logs"
TRAIN_LOG = LOG_DIR / f"{TRAIN_EXP}.log"
EVAL_LOG = LOG_DIR / f"{EVAL_EXP}.log"
STATUS_FILE = LOG_DIR / f"{TRAIN_EXP}_status.json"
SUMMARY_FILE = LOG_DIR / f"{TRAIN_EXP}_summary.json"


def write_status(payload):
    STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATUS_FILE.write_text(json.dumps(payload, indent=2) + "\n")


def final_checkpoint() -> Path:
    return ROOT / f"experiments/libero/LIBERO_OBJECT/quest/{TRAIN_EXP}/cotracker_agentview_hi/0/stage_1/multitask_model_epoch_0100.pth"


def eval_json_path() -> Path:
    return ROOT / f"experiments/evaluate/libero/LIBERO_OBJECT/quest/{EVAL_EXP}/cotracker_agentview_hi/0/stage_1/data.json"


def latest_checkpoint() -> Path:
    stage_dir = ROOT / f"experiments/libero/LIBERO_OBJECT/quest/{TRAIN_EXP}/cotracker_agentview_hi/0/stage_1"
    checkpoints = sorted(stage_dir.glob("multitask_model*.pth"))
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoint found under {stage_dir}")
    return checkpoints[-1]


def run_and_log(cmd, log_path: Path, env: dict, status: dict, phase_key: str) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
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
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "CUDA_VISIBLE_DEVICES": "1"}
    ckpt = final_checkpoint()
    eval_json = eval_json_path()

    status = {
        "experiment": TRAIN_EXP,
        "eval_experiment": EVAL_EXP,
        "gpu": "CUDA_VISIBLE_DEVICES=1 (RTX 4090 only)",
        "phase": "train",
        "running": False,
        "pid": None,
        "log_file": str(TRAIN_LOG),
        "last_heartbeat": None,
    }
    write_status(status)

    if not ckpt.exists():
        train_cmd = [
            sys.executable,
            "train.py",
            "--config-name",
            "train_prior",
            "task=libero_object",
            "algo=quest",
            f"exp_name={TRAIN_EXP}",
            "variant_name=cotracker_agentview_hi",
            "stage=1",
            f"checkpoint_path={STAGE0_CKPT}",
            "algo.policy.policy_prior.prediction_mode=level",
            "+algo.policy.action_refiner._target_=quest.algos.quest_modules.action_refiner.ActionResidualRefiner",
            "+algo.policy.action_refiner.action_dim=7",
            "+algo.policy.action_refiner.context_dim=384",
            "+algo.policy.action_refiner.hidden_dim=128",
            "+algo.policy.action_refiner.n_layers=3",
            "+algo.policy.action_refiner.dropout=0.1",
            "+algo.policy.action_refiner.residual_scale=0.25",
            "algo.action_refiner_loss_scale=1.0",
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
        ]
        rc = run_and_log(train_cmd, TRAIN_LOG, env, status, "train")
        if rc != 0:
            raise RuntimeError(f"Training failed, see {TRAIN_LOG}")
        ckpt = final_checkpoint() if final_checkpoint().exists() else latest_checkpoint()
    else:
        status["train_returncode"] = 0
        write_status(status)

    if eval_json.exists():
        with eval_json.open() as f:
            payload = json.load(f)
        SUMMARY_FILE.write_text(json.dumps(payload, indent=2) + "\n")
        write_status(
            {
                "phase": "done",
                "running": False,
                "pid": None,
                "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "summary_file": str(SUMMARY_FILE),
            }
        )
        return

    status.update(
        {
            "phase": "evaluate",
            "running": False,
            "pid": None,
            "log_file": str(EVAL_LOG),
            "checkpoint_path": str(ckpt),
        }
    )
    write_status(status)

    eval_cmd = [
        sys.executable,
        "evaluate_success_verbose.py",
        "task=libero_object",
        "algo=quest",
        f"exp_name={EVAL_EXP}",
        "variant_name=cotracker_agentview_hi",
        "stage=1",
        f"checkpoint_path={ckpt}",
        "make_unique_experiment_dir=false",
        "device=cuda:0",
        "seed=0",
        "rollout.rollouts_per_env=50",
    ]
    rc = run_and_log(eval_cmd, EVAL_LOG, env, status, "eval")
    if rc != 0:
        raise RuntimeError(f"Evaluation failed, see {EVAL_LOG}")

    with eval_json.open() as f:
        payload = json.load(f)
    SUMMARY_FILE.write_text(json.dumps(payload, indent=2) + "\n")
    write_status(
        {
            "phase": "done",
            "running": False,
            "pid": None,
            "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "summary_file": str(SUMMARY_FILE),
        }
    )


if __name__ == "__main__":
    main()
