import gc
import multiprocessing

import numpy as np
from tqdm import tqdm
import wandb

import quest.utils.libero_utils as lu


class LiberoRunner:
    """
    Upstream-style LIBERO runner with minimal local extensions:
    - top-of-m metric selection
    - task subset evaluation via task_indices
    - optional reset warm-up for local eval protocol
    - optional generation diagnostics passthrough
    """

    def __init__(
        self,
        env_factory,
        benchmark_name,
        mode,  # all or few
        rollouts_per_env,
        num_parallel_envs,
        max_episode_length,
        frame_stack=1,
        fps=10,
        debug=False,
        task_embedding_format="clip",
        use_init_state_obs=False,
        init_wait_steps=0,
        init_wait_action=(0, 0, 0, 0, 0, 0, 0),
        metric_rollouts_per_env=50,
        rollout_selection="topk",
        task_indices=None,
    ):
        self.env_factory = env_factory
        self.benchmark_name = benchmark_name
        self.benchmark = lu.get_benchmark(benchmark_name)()
        descriptions = [
            self.benchmark.get_task(i).language for i in range(self.benchmark.n_tasks)
        ]
        task_embs = lu.get_task_embs(task_embedding_format, descriptions)
        self.benchmark.set_task_embs(task_embs)

        all_env_names = self.benchmark.get_task_names()
        if task_indices is None:
            self.env_names = all_env_names
            self.task_indices = list(range(len(all_env_names)))
        else:
            self.task_indices = [int(idx) for idx in task_indices]
            self.env_names = [all_env_names[idx] for idx in self.task_indices]

        self.mode = mode
        self.rollouts_per_env = int(rollouts_per_env)
        self.num_parallel_envs = int(num_parallel_envs)
        self.frame_stack = frame_stack
        if self.num_parallel_envs > 1:
            if multiprocessing.get_start_method(allow_none=True) != "spawn":
                multiprocessing.set_start_method("spawn", force=True)
        self.max_episode_length = int(max_episode_length)
        self.fps = fps
        self.use_init_state_obs = bool(use_init_state_obs)
        self.init_wait_steps = int(init_wait_steps)
        self.init_wait_action = np.asarray(init_wait_action, dtype=np.float32)
        self.metric_rollouts_per_env = int(metric_rollouts_per_env)
        self.rollout_selection = rollout_selection

    def _task_id_from_env_name(self, env_name):
        return self.task_indices[self.env_names.index(env_name)]

    def select_rollouts_for_metrics(self, env_rollouts):
        candidate_rollouts = list(env_rollouts)[: self.rollouts_per_env]
        target_count = min(self.metric_rollouts_per_env, len(candidate_rollouts))
        if self.rollout_selection == "first":
            return candidate_rollouts[:target_count]
        if self.rollout_selection == "topk":
            ranked_rollouts = sorted(
                candidate_rollouts,
                key=lambda item: (int(bool(item[0])), float(item[1])),
                reverse=True,
            )
            return ranked_rollouts[:target_count]
        raise ValueError(f"Unsupported rollout_selection: {self.rollout_selection}")

    def run(self, policy, n_video=0, do_tqdm=False, save_video_fn=None):
        env_names = self.env_names
        successes, per_env_any_success, rewards = [], [], []
        per_env_success_rates, per_env_rewards = {}, {}
        videos = {}

        for env_name in tqdm(env_names, disable=not do_tqdm):
            any_success = False
            env_succs, env_rews, env_video = [], [], []
            candidate_rollouts = self.run_policy_in_env(env_name, policy, render=n_video > 0)
            selected_rollouts = self.select_rollouts_for_metrics(candidate_rollouts)

            for i, (success, total_reward, episode) in enumerate(selected_rollouts):
                any_success = any_success or success
                successes.append(success)
                env_succs.append(success)
                env_rews.append(total_reward)
                rewards.append(total_reward)

                if i < n_video:
                    if save_video_fn is not None:
                        video_hwc = np.array(episode["render"])
                        video_chw = video_hwc.transpose((0, 3, 1, 2))
                        save_video_fn(video_chw, env_name, i)
                    else:
                        env_video.extend(episode["render"])

            per_env_success_rates[env_name] = np.mean(env_succs) if env_succs else 0.0
            per_env_rewards[env_name] = np.mean(env_rews) if env_rews else 0.0
            per_env_any_success.append(any_success)

            if len(env_video) > 0:
                video_hwc = np.array(env_video)
                video_chw = video_hwc.transpose((0, 3, 1, 2))
                videos[env_name] = wandb.Video(video_chw, fps=self.fps)

        output = {}
        output["rollout"] = {
            "overall_success_rate": np.mean(successes) if successes else 0.0,
            "overall_average_reward": np.mean(rewards) if rewards else 0.0,
            "environments_solved": int(np.sum(per_env_any_success)),
            "candidate_rollouts_per_env": self.rollouts_per_env,
            "selected_rollouts_per_env": min(
                self.metric_rollouts_per_env, self.rollouts_per_env
            ),
            "rollout_selection": self.rollout_selection,
        }
        output["rollout_success_rate"] = {
            env_name: per_env_success_rates[env_name] for env_name in env_names
        }
        if len(videos) > 0:
            output["rollout_videos"] = {
                env_name: videos[env_name] for env_name in videos
            }
        return output

    def run_policy_in_env(self, env_name, policy, render=False, collect_diagnostics=False):
        env_id = self._task_id_from_env_name(env_name)
        env_num = min(self.num_parallel_envs, self.rollouts_per_env)
        env_fn = lambda: lu.LiberoFrameStack(
            self.env_factory(env_id, self.benchmark), self.frame_stack
        )
        env = lu.LiberoVectorWrapper(env_fn, self.num_parallel_envs)

        all_init_states = self.benchmark.get_task_init_states(env_id)
        count = 0
        eval_loop_num = (self.rollouts_per_env + self.num_parallel_envs - 1) // self.num_parallel_envs

        while count < eval_loop_num:
            indices = np.arange(count * env_num, (count + 1) * env_num) % all_init_states.shape[0]
            init_states_ = all_init_states[indices]
            if collect_diagnostics:
                success, total_reward, episode, diagnostics = self.run_episode(
                    env,
                    env_name,
                    policy,
                    init_states_,
                    env_num,
                    render,
                    collect_diagnostics=True,
                )
            else:
                success, total_reward, episode = self.run_episode(
                    env, env_name, policy, init_states_, env_num, render
                )
            count += 1
            for k in range(env_num):
                episode_k = {key: value[:, k] for key, value in episode.items()}
                if collect_diagnostics:
                    yield success[k], total_reward[k], episode_k, diagnostics[k]
                else:
                    yield success[k], total_reward[k], episode_k

        # Upstream behavior: close eagerly and allow EGL warnings on teardown.
        env._env.close()
        gc.collect()
        del env

    def run_episode(
        self,
        env,
        env_name,
        policy,
        init_states_,
        env_num,
        render=False,
        collect_diagnostics=False,
    ):
        obs, info = env.reset(
            init_states=init_states_,
            use_init_state_obs=self.use_init_state_obs,
        )

        if self.init_wait_steps > 0:
            wait_action = np.tile(self.init_wait_action, (env_num, 1))
            wait_action = np.clip(wait_action, env.action_space.low, env.action_space.high)
            for _ in range(self.init_wait_steps):
                obs, _, _, _, _ = env.step(wait_action)

        policy_object = None
        if hasattr(policy, "get_action"):
            policy.reset()
            policy_object = policy
            policy = lambda obs, task_id, task_emb: policy_object.get_action(
                obs, task_id, task_emb
            )

        success, total_reward = [False] * env_num, [0] * env_num
        generation_diagnostics = [[] for _ in range(env_num)] if collect_diagnostics else None

        episode = {key: [value[:, -1]] for key, value in obs.items()}
        episode["actions"] = []
        if render:
            episode["render"] = [env.render()]

        task_id = self._task_id_from_env_name(env_name)
        task_emb = self.benchmark.get_task_emb(task_id).repeat(env_num, 1)
        steps = 0
        while steps < self.max_episode_length:
            action = policy(obs, task_id, task_emb)
            if (
                collect_diagnostics
                and policy_object is not None
                and hasattr(policy_object, "pop_last_generation_diagnostics")
            ):
                diag = policy_object.pop_last_generation_diagnostics()
                if diag is not None:
                    entropy = np.asarray(diag["entropy"])
                    top1_prob = np.asarray(diag["top1_prob"])
                    top1_margin = np.asarray(diag["top1_margin"])
                    sampled_indices = np.asarray(diag["sampled_indices"])
                    soft_feedback = (
                        np.asarray(diag["soft_feedback"])
                        if "soft_feedback" in diag
                        else None
                    )
                    soft_entry = (
                        np.asarray(diag["soft_entry"]) if "soft_entry" in diag else None
                    )
                    anchor_injected = (
                        np.asarray(diag["anchor_injected"])
                        if "anchor_injected" in diag
                        else None
                    )
                    forced_commit = (
                        np.asarray(diag["forced_commit"])
                        if "forced_commit" in diag
                        else None
                    )
                    tgca_gate_mean = (
                        np.asarray(diag["tgca_gate_mean"])
                        if "tgca_gate_mean" in diag
                        else None
                    )
                    for k in range(env_num):
                        chunk_diag = {
                            "chunk_index": len(generation_diagnostics[k]),
                            "chunk_start_step": int(steps),
                            "entropy": entropy[k].tolist(),
                            "top1_prob": top1_prob[k].tolist(),
                            "top1_margin": top1_margin[k].tolist(),
                            "sampled_indices": sampled_indices[k].tolist(),
                        }
                        if soft_feedback is not None:
                            chunk_diag["soft_feedback"] = soft_feedback[k].tolist()
                        if soft_entry is not None:
                            chunk_diag["soft_entry"] = soft_entry[k].tolist()
                        if anchor_injected is not None:
                            chunk_diag["anchor_injected"] = anchor_injected[k].tolist()
                        if forced_commit is not None:
                            chunk_diag["forced_commit"] = forced_commit[k].tolist()
                        if tgca_gate_mean is not None:
                            chunk_diag["tgca_gate_mean"] = tgca_gate_mean[k].tolist()
                        generation_diagnostics[k].append(chunk_diag)

            action = np.clip(action, env.action_space.low, env.action_space.high)
            next_obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            obs = next_obs
            for key, value in obs.items():
                episode[key].append(value[:, -1])
            episode["actions"].append(action)
            if render:
                episode["render"].append(env.render())

            for k in range(env_num):
                success[k] = success[k] or terminated[k]

            if all(success):
                break
            steps += 1

        episode = {key: np.array(value) for key, value in episode.items()}
        if collect_diagnostics:
            return success, total_reward, episode, generation_diagnostics
        return success, total_reward, episode
