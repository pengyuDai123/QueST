# import copy

# # import gym.spaces
# # import gym.wrappers
# import gymnasium
# from collections import OrderedDict, deque
# import os
# import numpy as np
# import quest.utils.file_utils as FileUtils
# import quest.utils.obs_utils as ObsUtils
# import quest.utils.utils as utils
# from PIL import Image
# from quest.utils.dataset import SequenceDataset
# from torch.utils.data import Dataset
# from quest.utils.frame_stack import FrameStackObservationFixed
# import torch
# import torch.nn as nn
# from torch.utils.data import ConcatDataset
# # import gym
# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# from libero.libero.benchmark import get_benchmark
# from transformers import AutoModel, AutoTokenizer, logging
# from hydra.utils import to_absolute_path
# import time
# from libero.libero import get_libero_path
# from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv, DummyVectorEnv
# from libero.libero.utils.time_utils import Timer
# import multiprocessing
# import math
# import matplotlib.pyplot as plt
# import robosuite.utils.transform_utils as T
# import h5py
# from gymnasium.vector.utils import batch_space
# from tqdm import trange
# np.set_printoptions(suppress=True)


# class LiberoVectorWrapper(gymnasium.Env):
#     def __init__(self,
#                  env_factory,
#                  env_num):
#         env_creation, count = False, 0
#         while not env_creation and count < 5:
#             try:
#                 if env_num == 1:
#                     env = DummyVectorEnv([env_factory])
#                 else:
#                     env = SubprocVectorEnv([env_factory for _ in range(env_num)])
#                 env_creation = True
#             except Exception as e:
#                 print(e)
#                 time.sleep(5)
#                 count += 1
#         if count >= 5:
#             raise Exception("Failed to create environment")
#         self._env = env
#         self.action_space = batch_space(self._env.action_space[0], env_num)
#         self.observation_space = batch_space(self._env.observation_space[0], env_num)

#     def reset(self, init_states, *args, **kwargs):
#         obs, info = self._env.reset(*args, **kwargs)
#         obs = self.process_obs(obs)
#         self._env.set_init_state(init_states)
#         return obs, info
    
#     def step(self, *args, **kwargs):
#         obs, reward, terminated, truncated, info = self._env.step(*args, **kwargs)
#         obs = self.process_obs(obs)
#         return obs, reward, terminated, truncated, info
    
#     def render(self, *args, **kwargs):
#         return self._env.render(*args, **kwargs)

#     def process_obs(self, obs):
#         """LIBERO vectorization wrapper does not handle dict obs well"""
#         obs_out = {key: [] for key in obs[0]}
#         for env_obs in obs:
#             for key in obs_out:
#                 obs_out[key].append(env_obs[key])
#         for key in obs_out:
#             obs_out[key] = np.array(obs_out[key])
#         return obs_out


# class LiberoFrameStack(FrameStackObservationFixed):
#     def set_init_state(self, *args, **kwargs):
#         return self.env.set_init_state(*args, **kwargs)


# class LiberoWrapper(gymnasium.Env):
#     def __init__(self,
#                  task_id,
#                  benchmark,
#                  shape_meta,
#                  obs_key_mapping,
#                  img_height=128,
#                  img_width=128,
#                  cameras=('agentview', 'robot0_eye_in_hand'),
#                  device="cuda",):
#         self.img_width = img_width
#         self.img_height = img_height
#         obs_meta = shape_meta['observation']
#         self.rgb_outputs = list(obs_meta['rgb'])
#         self.lowdim_outputs = list(obs_meta['lowdim'])
#         self.cameras = cameras
#         self.obs_key_mapping = obs_key_mapping

#         self.device = device
#         env_args = {
#             "bddl_file_name": benchmark.get_task_bddl_file_path(task_id),
#             "camera_heights": img_height,
#             "camera_widths": img_width,
#             'camera_names': cameras
#         }

#         env = OffScreenRenderEnv(**env_args)
#         self.env = env

#         obs_space_dict = {}
#         for key in self.rgb_outputs:
#             obs_space_dict[key] = gymnasium.spaces.Box(
#                 low=0,
#                 high=255,
#                 shape=(img_height, img_width, 3),
#                 dtype=np.uint8
#             )
#         for key in self.lowdim_outputs:
#             obs_space_dict[key] = gymnasium.spaces.Box(
#                 low=-np.inf,
#                 high=np.inf,
#                 shape=(obs_meta['lowdim'][key],),
#                 dtype=np.float32
#             )
#         self.observation_space = gymnasium.spaces.Dict(obs_space_dict)
#         self.action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(7,), dtype=np.float32)
#         self.render_out = None

#     def reset(self, init_states=None, **kwargs):
#         self.env.reset()
#         if init_states is not None:
#             raw_obs = self.env.set_init_state(init_states)
#         # dummy actions [ 7] all zeros for initial physics simulation (as in the original LIBERO code)
#         dummy = np.zeros((7,))
#         for _ in range(5):
#             raw_obs, _, _, _ = self.env.step(dummy)
#         return self.make_obs(raw_obs), {}

#     def step(self, action):
#         raw_obs, reward, truncated, info = self.env.step(action)
#         obs = self.make_obs(raw_obs)
#         info['success'] = self.env.check_success()
#         terminated = info['success']
#         return obs, reward, terminated, truncated, info
    
#     def set_init_state(self, *args, **kwargs):
#         self.env.set_init_state(*args, **kwargs)

#     def make_obs(self, raw_obs):
#         obs = {}
#         self.render_out = raw_obs[f'{self.cameras[0]}_image'][::-1]

#         for key in self.rgb_outputs:
#             obs[key] = raw_obs[self.obs_key_mapping[key]]

#         for key in self.lowdim_outputs:
#             obs[key] = raw_obs[self.obs_key_mapping[key]]
        
#         return obs
    
#     def render(self, *args, **kwargs):
#         return self.render_out

# def build_dataset(data_prefix,
#                   suite_name,
#                   benchmark_name, 
#                   mode, 
#                   seq_len, 
#                   frame_stack,
#                   shape_meta,
#                   n_demos,
#                   extra_obs_modality=None,
#                   obs_seq_len=1, 
#                   load_obs=True,
#                   task_embedding_format="clip",
#                   ):
#     benchmark = get_benchmark(benchmark_name)()
#     n_tasks = benchmark.n_tasks
#     few_shot_demos = np.linspace(0, 49, n_demos, dtype=int).tolist() if mode == 'fewshot' else None
#     few_shot_demos_list = [f"demo_{i}" for i in few_shot_demos] if few_shot_demos is not None else None
    
#     manip_datasets = []
#     descriptions = []
#     # for key, value in shape_meta
#     obs_modality = {
#         'rgb': list(shape_meta['observation']['rgb'].keys()),
#         'low_dim': list(shape_meta['observation']['lowdim'].keys()),
#     }
#     if extra_obs_modality is not None:
#         for key in extra_obs_modality:
#             obs_modality[key] = obs_modality[key] + extra_obs_modality[key]
#     # breakpoint()
#     ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})
#     for i in trange(n_tasks):
#         task_i_dataset = get_dataset(
#             dataset_path=os.path.join(
#                 data_prefix, suite_name, benchmark.get_task_demonstration(i)
#             ),
#             obs_modality=obs_modality,
#             seq_len=seq_len,
#             obs_seq_len=obs_seq_len,
#             frame_stack=frame_stack,
#             load_obs=load_obs,
#             few_demos = few_shot_demos_list,
#             n_demos=n_demos,
#         )
#         task_description = benchmark.get_task(i).language
#         descriptions.append(task_description)
#         manip_datasets.append(task_i_dataset)
#     task_embs = get_task_embs(task_embedding_format, descriptions)
#     benchmark.set_task_embs(task_embs)
#     datasets = [
#         SequenceVLDataset(ds, emb, i) for i,(ds, emb) in enumerate(zip(manip_datasets, task_embs))
#     ]
#     n_demos = [data.n_demos for data in datasets]
#     n_sequences = [data.total_num_sequences for data in datasets]
#     concat_dataset = ConcatDataset(datasets)
#     print("\n===================  Benchmark Information  ===================")
#     print(f" Name: {benchmark.name}")
#     print(f" # Tasks: {n_tasks}")
#     print(" # demonstrations: " + " ".join(f"({x})" for x in n_demos))
#     print(" # sequences: " + " ".join(f"({x})" for x in n_sequences))
#     print("=======================================================================\n")
#     return concat_dataset

# def get_dataset(
#     dataset_path,
#     obs_modality,
#     seq_len=1,
#     obs_seq_len=1,
#     frame_stack=1,
#     filter_key=None,
#     hdf5_cache_mode="low_dim",
#     load_obs=True,
#     few_demos=None,
#     n_demos=None,
#     ):
#     all_obs_keys = []
#     for modality_name, modality_list in obs_modality.items():
#         all_obs_keys += modality_list
#     shape_meta = FileUtils.get_shape_metadata_from_dataset(
#         dataset_path=dataset_path, all_obs_keys=all_obs_keys, verbose=False
#     )
#     seq_len = seq_len
#     filter_key = filter_key
#     if load_obs:
#         obs_keys = shape_meta["all_obs_keys"]
#     else:
#         obs_keys = []
#     dataset = SequenceDataset(
#         hdf5_path=dataset_path,
#         obs_keys=obs_keys,
#         dataset_keys=["actions"],
#         load_next_obs=False,
#         frame_stack=frame_stack,
#         seq_length=seq_len,  # length-10 temporal sequences
#         obs_seq_length=obs_seq_len,
#         pad_frame_stack=True,
#         pad_seq_length=True,  # pad last obs per trajectory to ensure all sequences are sampled
#         get_pad_mask=False,
#         goal_mode=None,
#         hdf5_cache_mode=hdf5_cache_mode,  # cache dataset in memory to avoid repeated file i/o
#         hdf5_use_swmr=False,
#         hdf5_normalize_obs=None,
#         filter_by_attribute=filter_key,  # can optionally provide a filter key here
#         few_demos=few_demos,
#         n_demos=n_demos,
#     )
#     return dataset

# class SequenceVLDataset(Dataset):
#     def __init__(self, sequence_dataset, task_emb, task_id):
#         self.sequence_dataset = sequence_dataset
#         self.task_emb = task_emb
#         self.task_id = task_id
#         self.n_demos = self.sequence_dataset.n_demos
#         self.total_num_sequences = self.sequence_dataset.total_num_sequences

#     def __len__(self):
#         return len(self.sequence_dataset)

#     def __getitem__(self, idx):
#         return_dict = self.sequence_dataset.__getitem__(idx)
#         return_dict["task_emb"] = self.task_emb
#         return_dict["task_id"] = self.task_id
#         return return_dict

# def get_task_embs(task_embedding_format, descriptions):
#     logging.set_verbosity_error()

#     if task_embedding_format == "bert":

#         bert_path = "/home/dell/EASON1/questnew/bert-base-cased"
#         tz = AutoTokenizer.from_pretrained(bert_path, clean_up_tokenization_spaces=True)
#         model = AutoModel.from_pretrained(bert_path)
#         tokens = tz(
#             text=descriptions,  # the sentence to be encoded
#             add_special_tokens=True,  # Add [CLS] and [SEP]
#             max_length=25,  # maximum length of a sentence
#             padding="max_length",
#             return_attention_mask=True,  # Generate the attention mask
#             return_tensors="pt",  # ask the function to return PyTorch tensors
#         )
#         masks = tokens["attention_mask"]
#         input_ids = tokens["input_ids"]
#         task_embs = model(tokens["input_ids"], tokens["attention_mask"])[
#             "pooler_output"
#         ].detach()
#     elif task_embedding_format == "gpt2":
#         tz = AutoTokenizer.from_pretrained("gpt2")
#         tz.pad_token = tz.eos_token
#         model = AutoModel.from_pretrained("gpt2")
#         tokens = tz(
#             text=descriptions,  # the sentence to be encoded
#             add_special_tokens=True,  # Add [CLS] and [SEP]
#             max_length=25,  # maximum length of a sentence
#             padding="max_length",
#             return_attention_mask=True,  # Generate the attention mask
#             return_tensors="pt",  # ask the function to return PyTorch tensors
#         )
#         task_embs = model(**tokens)["last_hidden_state"].detach()[:, -1]
#     elif task_embedding_format == "clip":
#         tz = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32", clean_up_tokenization_spaces=True)
#         model = AutoModel.from_pretrained("openai/clip-vit-base-patch32")
#         tokens = tz(
#             text=descriptions,  # the sentence to be encoded
#             add_special_tokens=True,  # Add [CLS] and [SEP]
#             max_length=25,  # maximum length of a sentence
#             padding="max_length",
#             return_attention_mask=True,  # Generate the attention mask
#             return_tensors="pt",  # ask the function to return PyTorch tensors
#         )
#         task_embs = model.get_text_features(**tokens).detach()
#     elif task_embedding_format == "roberta":
#         tz = AutoTokenizer.from_pretrained("roberta-base")
#         tz.pad_token = tz.eos_token
#         model = AutoModel.from_pretrained("roberta-base")
#         tokens = tz(
#             text=descriptions,  # the sentence to be encoded
#             add_special_tokens=True,  # Add [CLS] and [SEP]
#             max_length=25,  # maximum length of a sentence
#             padding="max_length",
#             return_attention_mask=True,  # Generate the attention mask
#             return_tensors="pt",  # ask the function to return PyTorch tensors
#         )
#         task_embs = model(**tokens)["pooler_output"].detach()
#     return task_embs



"""
修改后的 libero_utils.py

添加双路径轨迹加载支持 (方案 A)

主要修改:
1. build_dataset() 添加 traj_prefix 和 load_trajectory 参数
2. get_dataset() 传递轨迹相关参数
3. SequenceVLDataset 添加轨迹加载逻辑
"""

# import copy
# import gymnasium
# from collections import OrderedDict, deque
# import os
# import numpy as np
# import quest.utils.file_utils as FileUtils
# import quest.utils.obs_utils as ObsUtils
# import quest.utils.utils as utils
# from PIL import Image
# from quest.utils.dataset import SequenceDataset
# from torch.utils.data import Dataset
# from quest.utils.frame_stack import FrameStackObservationFixed
# import torch
# import torch.nn as nn
# from torch.utils.data import ConcatDataset
# import h5py

# os.environ["TOKENIZERS_PARALLELISM"] = "false"
# from libero.libero.benchmark import get_benchmark
# from transformers import AutoModel, AutoTokenizer, logging
# from hydra.utils import to_absolute_path
# import time
# from libero.libero import get_libero_path
# from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv, DummyVectorEnv
# from libero.libero.utils.time_utils import Timer
# import multiprocessing
# import math
# import matplotlib.pyplot as plt
# import robosuite.utils.transform_utils as T
# from gymnasium.vector.utils import batch_space
# from tqdm import trange

# np.set_printoptions(suppress=True)


# # ============================================================================
# # 环境相关类（保持不变）
# # ============================================================================

# class LiberoVectorWrapper(gymnasium.Env):
#     def __init__(self,
#                  env_factory,
#                  env_num):
#         env_creation, count = False, 0
#         while not env_creation and count < 5:
#             try:
#                 if env_num == 1:
#                     env = DummyVectorEnv([env_factory])
#                 else:
#                     env = SubprocVectorEnv([env_factory for _ in range(env_num)])
#                 env_creation = True
#             except Exception as e:
#                 print(e)
#                 time.sleep(5)
#                 count += 1
#         if count >= 5:
#             raise Exception("Failed to create environment")
#         self._env = env
#         self.action_space = batch_space(self._env.action_space[0], env_num)
#         self.observation_space = batch_space(self._env.observation_space[0], env_num)

#     def reset(self, init_states, *args, **kwargs):
#         obs, info = self._env.reset(*args, **kwargs)
#         obs = self.process_obs(obs)
#         self._env.set_init_state(init_states)
#         return obs, info
    
#     def step(self, *args, **kwargs):
#         obs, reward, terminated, truncated, info = self._env.step(*args, **kwargs)
#         obs = self.process_obs(obs)
#         return obs, reward, terminated, truncated, info
    
#     def render(self, *args, **kwargs):
#         return self._env.render(*args, **kwargs)

#     def process_obs(self, obs):
#         """LIBERO vectorization wrapper does not handle dict obs well"""
#         obs_out = {key: [] for key in obs[0]}
#         for env_obs in obs:
#             for key in obs_out:
#                 obs_out[key].append(env_obs[key])
#         for key in obs_out:
#             obs_out[key] = np.array(obs_out[key])
#         return obs_out


# class LiberoFrameStack(FrameStackObservationFixed):
#     def set_init_state(self, *args, **kwargs):
#         return self.env.set_init_state(*args, **kwargs)


# class LiberoWrapper(gymnasium.Env):
#     def __init__(self,
#                  task_id,
#                  benchmark,
#                  shape_meta,
#                  obs_key_mapping,
#                  img_height=128,
#                  img_width=128,
#                  cameras=('agentview', 'robot0_eye_in_hand'),
#                  device="cuda",):
#         self.img_width = img_width
#         self.img_height = img_height
#         obs_meta = shape_meta['observation']
#         self.rgb_outputs = list(obs_meta['rgb'])
#         self.lowdim_outputs = list(obs_meta['lowdim'])
#         self.cameras = cameras
#         self.obs_key_mapping = obs_key_mapping

#         self.device = device
#         env_args = {
#             "bddl_file_name": benchmark.get_task_bddl_file_path(task_id),
#             "camera_heights": img_height,
#             "camera_widths": img_width,
#             'camera_names': cameras
#         }

#         env = OffScreenRenderEnv(**env_args)
#         self.env = env

#         obs_space_dict = {}
#         for key in self.rgb_outputs:
#             obs_space_dict[key] = gymnasium.spaces.Box(
#                 low=0,
#                 high=255,
#                 shape=(img_height, img_width, 3),
#                 dtype=np.uint8
#             )
#         for key in self.lowdim_outputs:
#             obs_space_dict[key] = gymnasium.spaces.Box(
#                 low=-np.inf,
#                 high=np.inf,
#                 shape=(obs_meta['lowdim'][key],),
#                 dtype=np.float32
#             )
#         self.observation_space = gymnasium.spaces.Dict(obs_space_dict)
#         self.action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(7,), dtype=np.float32)
#         self.render_out = None

#     def reset(self, init_states=None, **kwargs):
#         self.env.reset()
#         if init_states is not None:
#             raw_obs = self.env.set_init_state(init_states)
#         dummy = np.zeros((7,))
#         for _ in range(5):
#             raw_obs, _, _, _ = self.env.step(dummy)
#         return self.make_obs(raw_obs), {}

#     def step(self, action):
#         raw_obs, reward, truncated, info = self.env.step(action)
#         obs = self.make_obs(raw_obs)
#         info['success'] = self.env.check_success()
#         terminated = info['success']
#         return obs, reward, terminated, truncated, info
    
#     def set_init_state(self, *args, **kwargs):
#         self.env.set_init_state(*args, **kwargs)

#     def make_obs(self, raw_obs):
#         obs = {}
#         self.render_out = raw_obs[f'{self.cameras[0]}_image'][::-1]

#         for key in self.rgb_outputs:
#             obs[key] = raw_obs[self.obs_key_mapping[key]]

#         for key in self.lowdim_outputs:
#             obs[key] = raw_obs[self.obs_key_mapping[key]]
        
#         return obs
    
#     def render(self, *args, **kwargs):
#         return self.render_out


# # ============================================================================
# # 数据集相关类（修改部分）
# # ============================================================================

# def build_dataset(
#     data_prefix,
#     suite_name,
#     benchmark_name, 
#     mode, 
#     seq_len, 
#     frame_stack,
#     shape_meta,
#     n_demos,
#     extra_obs_modality=None,
#     obs_seq_len=1, 
#     load_obs=True,
#     task_embedding_format="clip",
#     # ========== 新增：轨迹相关参数 ==========
#     traj_prefix=None,
#     load_trajectory=False,
#     # ========================================
# ):
#     """
#     构建数据集
    
#     新增参数:
#         traj_prefix: 轨迹数据路径前缀
#         load_trajectory: 是否加载轨迹数据
#     """
#     benchmark = get_benchmark(benchmark_name)()
#     n_tasks = benchmark.n_tasks
#     few_shot_demos = np.linspace(0, 49, n_demos, dtype=int).tolist() if mode == 'fewshot' else None
#     few_shot_demos_list = [f"demo_{i}" for i in few_shot_demos] if few_shot_demos is not None else None
    
#     manip_datasets = []
#     descriptions = []
    
#     obs_modality = {
#         'rgb': list(shape_meta['observation']['rgb'].keys()),
#         'low_dim': list(shape_meta['observation']['lowdim'].keys()),
#     }
#     if extra_obs_modality is not None:
#         for key in extra_obs_modality:
#             obs_modality[key] = obs_modality[key] + extra_obs_modality[key]
    
#     ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})
    
#     for i in trange(n_tasks, desc="Loading datasets"):
#         task_demo_file = benchmark.get_task_demonstration(i)
        
#         task_i_dataset = get_dataset(
#             dataset_path=os.path.join(data_prefix, suite_name, task_demo_file),
#             obs_modality=obs_modality,
#             seq_len=seq_len,
#             obs_seq_len=obs_seq_len,
#             frame_stack=frame_stack,
#             load_obs=load_obs,
#             few_demos=few_shot_demos_list,
#             n_demos=n_demos,
#         )
        
#         task_description = benchmark.get_task(i).language
#         descriptions.append(task_description)
#         manip_datasets.append(task_i_dataset)
    
#     task_embs = get_task_embs(task_embedding_format, descriptions)
#     benchmark.set_task_embs(task_embs)
    
#     # ========== 修改：创建带轨迹支持的数据集 ==========
#     datasets = []
#     for i, (ds, emb) in enumerate(zip(manip_datasets, task_embs)):
#         task_demo_file = benchmark.get_task_demonstration(i)
        
#         if load_trajectory and traj_prefix is not None:
#             # 构造轨迹文件夹路径
#             # 原始: pick_up_xxx_demo.hdf5
#             # 轨迹文件夹: pick_up_xxx_demo/
#             task_folder_name = task_demo_file.replace('.hdf5', '')
#             traj_folder = os.path.join(traj_prefix, suite_name, task_folder_name)
            
#             dataset = SequenceVLDatasetWithTrajectory(
#                 sequence_dataset=ds,
#                 task_emb=emb,
#                 task_id=i,
#                 traj_folder=traj_folder,
#                 seq_len=seq_len,
#             )
#         else:
#             dataset = SequenceVLDataset(ds, emb, i)
        
#         datasets.append(dataset)
#     # =================================================
    
#     n_demos_list = [data.n_demos for data in datasets]
#     n_sequences = [data.total_num_sequences for data in datasets]
#     concat_dataset = ConcatDataset(datasets)
    
#     print("\n===================  Benchmark Information  ===================")
#     print(f" Name: {benchmark.name}")
#     print(f" # Tasks: {n_tasks}")
#     print(" # demonstrations: " + " ".join(f"({x})" for x in n_demos_list))
#     print(" # sequences: " + " ".join(f"({x})" for x in n_sequences))
#     if load_trajectory:
#         print(f" Trajectory loading: ENABLED (from {traj_prefix})")
#     else:
#         print(f" Trajectory loading: DISABLED")
#     print("=======================================================================\n")
    
#     return concat_dataset


# def get_dataset(
#     dataset_path,
#     obs_modality,
#     seq_len=1,
#     obs_seq_len=1,
#     frame_stack=1,
#     filter_key=None,
#     hdf5_cache_mode="low_dim",
#     load_obs=True,
#     few_demos=None,
#     n_demos=None,
# ):
#     """获取单个任务的数据集（保持不变）"""
#     all_obs_keys = []
#     for modality_name, modality_list in obs_modality.items():
#         all_obs_keys += modality_list
    
#     shape_meta = FileUtils.get_shape_metadata_from_dataset(
#         dataset_path=dataset_path, all_obs_keys=all_obs_keys, verbose=False
#     )
    
#     if load_obs:
#         obs_keys = shape_meta["all_obs_keys"]
#     else:
#         obs_keys = []
    
#     dataset = SequenceDataset(
#         hdf5_path=dataset_path,
#         obs_keys=obs_keys,
#         dataset_keys=["actions"],
#         load_next_obs=False,
#         frame_stack=frame_stack,
#         seq_length=seq_len,
#         obs_seq_length=obs_seq_len,
#         pad_frame_stack=True,
#         pad_seq_length=True,
#         get_pad_mask=False,
#         goal_mode=None,
#         hdf5_cache_mode=hdf5_cache_mode,
#         hdf5_use_swmr=False,
#         hdf5_normalize_obs=None,
#         filter_by_attribute=filter_key,
#         few_demos=few_demos,
#         n_demos=n_demos,
#     )
#     return dataset


# class SequenceVLDataset(Dataset):
#     """原始数据集类（保持不变）"""
    
#     def __init__(self, sequence_dataset, task_emb, task_id):
#         self.sequence_dataset = sequence_dataset
#         self.task_emb = task_emb
#         self.task_id = task_id
#         self.n_demos = self.sequence_dataset.n_demos
#         self.total_num_sequences = self.sequence_dataset.total_num_sequences

#     def __len__(self):
#         return len(self.sequence_dataset)

#     def __getitem__(self, idx):
#         return_dict = self.sequence_dataset.__getitem__(idx)
#         return_dict["task_emb"] = self.task_emb
#         return_dict["task_id"] = self.task_id
#         return return_dict


# class SequenceVLDatasetWithTrajectory(Dataset):
#     """
#     带轨迹加载的数据集类
    
#     支持从独立的轨迹文件夹加载轨迹数据
    
#     轨迹文件路径映射:
#         原始数据: {data_prefix}/{suite}/{task_name}_demo.hdf5 -> data/demo_X
#         轨迹数据: {traj_prefix}/{suite}/{task_name}_demo/demo_X.hdf5 -> root/agentview/tracks
#     """
    
#     def __init__(
#         self, 
#         sequence_dataset, 
#         task_emb, 
#         task_id, 
#         traj_folder,
#         seq_len,
#     ):
#         self.sequence_dataset = sequence_dataset
#         self.task_emb = task_emb
#         self.task_id = task_id
#         self.traj_folder = traj_folder
#         self.seq_len = seq_len
        
#         self.n_demos = self.sequence_dataset.n_demos
#         self.total_num_sequences = self.sequence_dataset.total_num_sequences
        
#         # 检查轨迹文件夹是否存在
#         self.traj_available = os.path.exists(traj_folder)
#         if self.traj_available:
#             print(f"  [Trajectory] Found: {traj_folder}")
#         else:
#             print(f"  [Trajectory] Not found: {traj_folder}, will use zero trajectories")
        
#         # 缓存轨迹文件句柄（可选，用于加速）
#         self._traj_cache = {}
        
#         # 构建索引映射
#         self._build_index_mapping()
    
#     def _build_index_mapping(self):
#         """
#         构建从序列索引到 (demo_idx, start_idx) 的映射
        
#         需要访问 SequenceDataset 的内部结构
#         """
#         # 尝试获取 demo 信息
#         # SequenceDataset 通常有 _index_to_demo_id 或类似属性
#         try:
#             if hasattr(self.sequence_dataset, '_index_to_demo_id'):
#                 self._index_to_demo_id = self.sequence_dataset._index_to_demo_id
#             elif hasattr(self.sequence_dataset, 'demos'):
#                 # 重建映射
#                 self._index_to_demo_id = {}
#                 idx = 0
#                 for demo_id, demo_data in self.sequence_dataset.demos.items():
#                     demo_length = len(demo_data['actions']) if 'actions' in demo_data else 0
#                     # 考虑序列长度
#                     n_sequences = max(1, demo_length - self.seq_len + 1)
#                     for seq_idx in range(n_sequences):
#                         self._index_to_demo_id[idx] = (demo_id, seq_idx)
#                         idx += 1
#             else:
#                 self._index_to_demo_id = None
#         except Exception as e:
#             print(f"  [Warning] Could not build index mapping: {e}")
#             self._index_to_demo_id = None
    
#     def _get_demo_info(self, idx):
#         """
#         获取序列索引对应的 demo 信息
        
#         Returns:
#             demo_idx: int, demo 编号
#             start_idx: int, 在该 demo 中的起始位置
#         """
#         # 方法 1: 使用预构建的映射
#         if self._index_to_demo_id is not None and idx in self._index_to_demo_id:
#             demo_id, seq_idx = self._index_to_demo_id[idx]
#             # demo_id 可能是 "demo_0" 格式，提取数字
#             if isinstance(demo_id, str):
#                 demo_idx = int(demo_id.split('_')[1])
#             else:
#                 demo_idx = demo_id
#             return demo_idx, seq_idx
        
#         # 方法 2: 尝试从 SequenceDataset 获取
#         try:
#             if hasattr(self.sequence_dataset, 'get_demo_info'):
#                 return self.sequence_dataset.get_demo_info(idx)
#         except:
#             pass
        
#         # 方法 3: 使用内部属性
#         try:
#             if hasattr(self.sequence_dataset, '_demo_id_to_start_indices'):
#                 demo_id_to_start = self.sequence_dataset._demo_id_to_start_indices
#                 demo_id_to_length = self.sequence_dataset._demo_id_to_demo_length
                
#                 cumsum = 0
#                 for demo_id in sorted(demo_id_to_start.keys()):
#                     demo_length = demo_id_to_length[demo_id]
#                     n_seqs = max(1, demo_length - self.seq_len + 1)
                    
#                     if idx < cumsum + n_seqs:
#                         demo_idx = int(demo_id.split('_')[1]) if isinstance(demo_id, str) else demo_id
#                         start_idx = idx - cumsum
#                         return demo_idx, start_idx
#                     cumsum += n_seqs
#         except:
#             pass
        
#         # 方法 4: 简单估算（假设均匀分布）
#         try:
#             n_demos = self.n_demos
#             seqs_per_demo = len(self) // n_demos
#             demo_idx = idx // seqs_per_demo
#             start_idx = (idx % seqs_per_demo)
#             return min(demo_idx, n_demos - 1), start_idx
#         except:
#             return 0, 0
    
#     def _load_trajectory(self, demo_idx, start_idx):
#         """
#         加载轨迹数据
        
#         Args:
#             demo_idx: demo 编号
#             start_idx: 序列起始位置
            
#         Returns:
#             tracks: (seq_len, 1, 2) 轨迹坐标，归一化到 [0, 1]
#             tracks_vis: (seq_len, 1) 可见性标志
#         """
#         if not self.traj_available:
#             return self._get_zero_trajectory()
        
#         traj_file_path = os.path.join(self.traj_folder, f"demo_{demo_idx}.hdf5")
        
#         if not os.path.exists(traj_file_path):
#             return self._get_zero_trajectory()
        
#         try:
#             # 使用缓存
#             if traj_file_path not in self._traj_cache:
#                 self._traj_cache[traj_file_path] = h5py.File(traj_file_path, 'r')
            
#             traj_file = self._traj_cache[traj_file_path]
            
#             # 读取轨迹数据
#             # 格式: (1, T, 1, 2) -> 我们需要 (seq_len, 1, 2)
#             tracks_full = traj_file['root/agentview/tracks'][0]  # (T, 1, 2)
#             vis_full = traj_file['root/agentview/vis'][0]  # (T, 1)
            
#             T_full = tracks_full.shape[0]
            
#             # 计算实际范围
#             end_idx = min(start_idx + self.seq_len, T_full)
#             actual_len = end_idx - start_idx
            
#             # 初始化输出
#             tracks = np.zeros((self.seq_len, 1, 2), dtype=np.float32)
#             tracks_vis = np.zeros((self.seq_len, 1), dtype=np.float32)
            
#             # 填充数据
#             if actual_len > 0:
#                 tracks[:actual_len] = tracks_full[start_idx:end_idx]
#                 tracks_vis[:actual_len] = vis_full[start_idx:end_idx]
            
#             # 如果序列不完整，用最后一个有效位置填充
#             if actual_len < self.seq_len and actual_len > 0:
#                 tracks[actual_len:] = tracks[actual_len - 1:actual_len]
#                 # vis 保持为 0（不可见）
            
#             return tracks, tracks_vis
            
#         except Exception as e:
#             # print(f"  [Warning] Failed to load trajectory from {traj_file_path}: {e}")
#             return self._get_zero_trajectory()
    
#     def _get_zero_trajectory(self):
#         """返回零轨迹（用于轨迹不可用时）"""
#         tracks = np.zeros((self.seq_len, 1, 2), dtype=np.float32)
#         tracks_vis = np.zeros((self.seq_len, 1), dtype=np.float32)
#         return tracks, tracks_vis
    
#     def __len__(self):
#         return len(self.sequence_dataset)
    
#     def __getitem__(self, idx):
#         # 获取原始数据
#         return_dict = self.sequence_dataset.__getitem__(idx)
#         return_dict["task_emb"] = self.task_emb
#         return_dict["task_id"] = self.task_id
        
#         # ========== 新增：加载轨迹 ==========
#         demo_idx, start_idx = self._get_demo_info(idx)
#         tracks, tracks_vis = self._load_trajectory(demo_idx, start_idx)
        
#         return_dict["tracks"] = tracks          # (seq_len, 1, 2)
#         return_dict["tracks_vis"] = tracks_vis  # (seq_len, 1)
#         # ====================================
        
#         return return_dict
    
#     def __del__(self):
#         """清理缓存的文件句柄"""
#         for f in self._traj_cache.values():
#             try:
#                 f.close()
#             except:
#                 pass


# # ============================================================================
# # 任务嵌入相关（保持不变）
# # ============================================================================

# def get_task_embs(task_embedding_format, descriptions):
#     logging.set_verbosity_error()

#     if task_embedding_format == "bert":
#         bert_path = "/home/dell/EASON1/questnew/bert-base-cased"
#         tz = AutoTokenizer.from_pretrained(bert_path, clean_up_tokenization_spaces=True)
#         model = AutoModel.from_pretrained(bert_path)
#         tokens = tz(
#             text=descriptions,
#             add_special_tokens=True,
#             max_length=25,
#             padding="max_length",
#             return_attention_mask=True,
#             return_tensors="pt",
#         )
#         masks = tokens["attention_mask"]
#         input_ids = tokens["input_ids"]
#         task_embs = model(tokens["input_ids"], tokens["attention_mask"])[
#             "pooler_output"
#         ].detach()
#     elif task_embedding_format == "gpt2":
#         tz = AutoTokenizer.from_pretrained("gpt2")
#         tz.pad_token = tz.eos_token
#         model = AutoModel.from_pretrained("gpt2")
#         tokens = tz(
#             text=descriptions,
#             add_special_tokens=True,
#             max_length=25,
#             padding="max_length",
#             return_attention_mask=True,
#             return_tensors="pt",
#         )
#         task_embs = model(**tokens)["last_hidden_state"].detach()[:, -1]
#     elif task_embedding_format == "clip":
#         tz = AutoTokenizer.from_pretrained("openai/clip-vit-base-patch32", clean_up_tokenization_spaces=True)
#         model = AutoModel.from_pretrained("openai/clip-vit-base-patch32")
#         tokens = tz(
#             text=descriptions,
#             add_special_tokens=True,
#             max_length=25,
#             padding="max_length",
#             return_attention_mask=True,
#             return_tensors="pt",
#         )
#         task_embs = model.get_text_features(**tokens).detach()
#     elif task_embedding_format == "roberta":
#         tz = AutoTokenizer.from_pretrained("roberta-base")
#         tz.pad_token = tz.eos_token
#         model = AutoModel.from_pretrained("roberta-base")
#         tokens = tz(
#             text=descriptions,
#             add_special_tokens=True,
#             max_length=25,
#             padding="max_length",
#             return_attention_mask=True,
#             return_tensors="pt",
#         )
#         task_embs = model(**tokens)["pooler_output"].detach()
    
#     return task_embs




"""
libero_utils.py - LIBERO 数据集工具

文件路径: /home/dell/EASON1/questnew/quest/utils/libero_utils.py
"""

import copy
import gymnasium
from collections import OrderedDict, deque
import os
import numpy as np
import quest.utils.file_utils as FileUtils
import quest.utils.obs_utils as ObsUtils
import quest.utils.utils as utils
from PIL import Image
from quest.utils.dataset import SequenceDataset
from torch.utils.data import Dataset
from quest.utils.frame_stack import FrameStackObservationFixed
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset
import h5py

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from libero.libero.benchmark import get_benchmark
from transformers import AutoModel, AutoTokenizer, logging
from hydra.utils import to_absolute_path
import time
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv, DummyVectorEnv
from libero.libero.utils.time_utils import Timer
import multiprocessing
import math
import matplotlib.pyplot as plt
import robosuite.utils.transform_utils as T
from gymnasium.vector.utils import batch_space
from tqdm import trange

np.set_printoptions(suppress=True)


# ============================================================================
# 环境相关类
# ============================================================================

class LiberoVectorWrapper(gymnasium.Env):
    def __init__(self,
                 env_factory,
                 env_num):
        env_creation, count = False, 0
        while not env_creation and count < 5:
            try:
                if env_num == 1:
                    env = DummyVectorEnv([env_factory])
                else:
                    env = SubprocVectorEnv([env_factory for _ in range(env_num)])
                env_creation = True
            except Exception as e:
                print(e)
                time.sleep(5)
                count += 1
        if count >= 5:
            raise Exception("Failed to create environment")
        self._env = env
        self.action_space = batch_space(self._env.action_space[0], env_num)
        self.observation_space = batch_space(self._env.observation_space[0], env_num)

    def reset(self, init_states, *args, **kwargs):
        obs, info = self._env.reset(*args, **kwargs)
        obs = self.process_obs(obs)
        self._env.set_init_state(init_states)
        return obs, info
  
    def step(self, *args, **kwargs):
        obs, reward, terminated, truncated, info = self._env.step(*args, **kwargs)
        obs = self.process_obs(obs)
        return obs, reward, terminated, truncated, info
  
    def render(self, *args, **kwargs):
        return self._env.render(*args, **kwargs)

    def process_obs(self, obs):
        """LIBERO vectorization wrapper does not handle dict obs well"""
        obs_out = {key: [] for key in obs[0]}
        for env_obs in obs:
            for key in obs_out:
                obs_out[key].append(env_obs[key])
        for key in obs_out:
            obs_out[key] = np.array(obs_out[key])
        return obs_out


class LiberoFrameStack(FrameStackObservationFixed):
    def set_init_state(self, *args, **kwargs):
        return self.env.set_init_state(*args, **kwargs)


class LiberoWrapper(gymnasium.Env):
    def __init__(self,
                 task_id,
                 benchmark,
                 shape_meta,
                 obs_key_mapping,
                 img_height=128,
                 img_width=128,
                 cameras=('agentview', 'robot0_eye_in_hand'),
                 device="cuda",):
        self.img_width = img_width
        self.img_height = img_height
        obs_meta = shape_meta['observation']
        self.rgb_outputs = list(obs_meta['rgb'])
        self.lowdim_outputs = list(obs_meta['lowdim'])
        self.cameras = cameras
        self.obs_key_mapping = obs_key_mapping

        self.device = device
        env_args = {
            "bddl_file_name": benchmark.get_task_bddl_file_path(task_id),
            "camera_heights": img_height,
            "camera_widths": img_width,
            'camera_names': cameras
        }

        env = OffScreenRenderEnv(**env_args)
        self.env = env

        obs_space_dict = {}
        for key in self.rgb_outputs:
            obs_space_dict[key] = gymnasium.spaces.Box(
                low=0,
                high=255,
                shape=(img_height, img_width, 3),
                dtype=np.uint8
            )
        for key in self.lowdim_outputs:
            obs_space_dict[key] = gymnasium.spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(obs_meta['lowdim'][key],),
                dtype=np.float32
            )
        self.observation_space = gymnasium.spaces.Dict(obs_space_dict)
        self.action_space = gymnasium.spaces.Box(low=-1, high=1, shape=(7,), dtype=np.float32)
        self.render_out = None

    def reset(self, init_states=None, **kwargs):
        self.env.reset()
        if init_states is not None:
            raw_obs = self.env.set_init_state(init_states)
        dummy = np.zeros((7,))
        for _ in range(5):
            raw_obs, _, _, _ = self.env.step(dummy)
        return self.make_obs(raw_obs), {}

    def step(self, action):
        raw_obs, reward, truncated, info = self.env.step(action)
        obs = self.make_obs(raw_obs)
        info['success'] = self.env.check_success()
        terminated = info['success']
        return obs, reward, terminated, truncated, info
  
    def set_init_state(self, *args, **kwargs):
        self.env.set_init_state(*args, **kwargs)

    def make_obs(self, raw_obs):
        obs = {}
        self.render_out = raw_obs[f'{self.cameras[0]}_image'][::-1]

        for key in self.rgb_outputs:
            obs[key] = raw_obs[self.obs_key_mapping[key]]

        for key in self.lowdim_outputs:
            obs[key] = raw_obs[self.obs_key_mapping[key]]
      
        return obs
  
    def render(self, *args, **kwargs):
        return self.render_out


# ============================================================================
# 数据集相关类
# ============================================================================

def build_dataset(
    data_prefix,
    suite_name,
    benchmark_name, 
    mode, 
    seq_len, 
    frame_stack,
    shape_meta,
    n_demos,
    extra_obs_modality=None,
    obs_seq_len=1, 
    load_obs=True,
    task_embedding_format="clip",
    # ========== 轨迹相关参数 ==========
    traj_prefix=None,
    load_trajectory=False,
    # ========================================
):
    """
    构建数据集
  
    参数:
        data_prefix: 数据路径前缀
        suite_name: 数据集名称 (如 'libero_object')
        benchmark_name: benchmark 名称
        mode: 模式 ('fewshot' 等)
        seq_len: 序列长度
        frame_stack: 帧堆叠数
        shape_meta: 形状元信息
        n_demos: demo 数量
        extra_obs_modality: 额外观测模态
        obs_seq_len: 观测序列长度
        load_obs: 是否加载观测
        task_embedding_format: 任务嵌入格式
        traj_prefix: 轨迹数据路径前缀 (已包含 suite_name，如 /media/dell/Getea1/dpy/data/libero_object)
        load_trajectory: 是否加载轨迹数据
    """
    benchmark = get_benchmark(benchmark_name)()
    n_tasks = benchmark.n_tasks
    few_shot_demos = np.linspace(0, 49, n_demos, dtype=int).tolist() if mode == 'fewshot' else None
    few_shot_demos_list = [f"demo_{i}" for i in few_shot_demos] if few_shot_demos is not None else None
  
    manip_datasets = []
    descriptions = []
  
    obs_modality = {
        'rgb': list(shape_meta['observation']['rgb'].keys()),
        'low_dim': list(shape_meta['observation']['lowdim'].keys()),
    }
    if extra_obs_modality is not None:
        for key in extra_obs_modality:
            obs_modality[key] = obs_modality[key] + extra_obs_modality[key]
  
    ObsUtils.initialize_obs_utils_with_obs_specs({"obs": obs_modality})
  
    for i in trange(n_tasks, desc="Loading datasets"):
        task_demo_file = benchmark.get_task_demonstration(i)
      
        task_i_dataset = get_dataset(
            dataset_path=os.path.join(data_prefix, suite_name, task_demo_file),
            obs_modality=obs_modality,
            seq_len=seq_len,
            obs_seq_len=obs_seq_len,
            frame_stack=frame_stack,
            load_obs=load_obs,
            few_demos=few_shot_demos_list,
            n_demos=n_demos,
        )
      
        task_description = benchmark.get_task(i).language
        descriptions.append(task_description)
        manip_datasets.append(task_i_dataset)
  
    task_embs = get_task_embs(task_embedding_format, descriptions)
    benchmark.set_task_embs(task_embs)
  
    # ========== 创建带轨迹支持的数据集 ==========
    datasets = []
    for i, (ds, emb) in enumerate(zip(manip_datasets, task_embs)):
        task_demo_file = benchmark.get_task_demonstration(i)
      
        if load_trajectory and traj_prefix is not None:
            # 构造轨迹文件夹路径
            # 原始: pick_up_xxx_demo.hdf5
            # 轨迹文件夹: pick_up_xxx_demo/
            task_folder_name = task_demo_file.replace('.hdf5', '')
            
            # ========== 关键修复 ==========
            # traj_prefix 已经包含 suite_name (如 /media/dell/Getea1/dpy/data/libero_object)
            # 所以直接拼接 task_folder_name，不需要再加 suite_name
            traj_folder = os.path.join(traj_prefix, task_folder_name)
            # ==============================
            
            # 调试输出
            if os.path.exists(traj_folder):
                print(f"  [OK] Trajectory folder found: {traj_folder}")
            else:
                print(f"  [Error] Trajectory folder NOT found: {traj_folder}")
          
            dataset = SequenceVLDatasetWithTrajectory(
                sequence_dataset=ds,
                task_emb=emb,
                task_id=i,
                traj_folder=traj_folder,
                seq_len=seq_len,
            )
        else:
            dataset = SequenceVLDataset(ds, emb, i)
      
        datasets.append(dataset)
    # =================================================
  
    n_demos_list = [data.n_demos for data in datasets]
    n_sequences = [data.total_num_sequences for data in datasets]
    concat_dataset = ConcatDataset(datasets)
  
    print("\n===================  Benchmark Information  ===================")
    print(f" Name: {benchmark.name}")
    print(f" # Tasks: {n_tasks}")
    print(" # demonstrations: " + " ".join(f"({x})" for x in n_demos_list))
    print(" # sequences: " + " ".join(f"({x})" for x in n_sequences))
    if load_trajectory:
        print(f" Trajectory loading: ENABLED (from {traj_prefix})")
    else:
        print(f" Trajectory loading: DISABLED")
    print("=======================================================================\n")
  
    return concat_dataset


def get_dataset(
    dataset_path,
    obs_modality,
    seq_len=1,
    obs_seq_len=1,
    frame_stack=1,
    filter_key=None,
    hdf5_cache_mode="low_dim",
    load_obs=True,
    few_demos=None,
    n_demos=None,
):
    """获取单个任务的数据集"""
    all_obs_keys = []
    for modality_name, modality_list in obs_modality.items():
        all_obs_keys += modality_list
  
    shape_meta = FileUtils.get_shape_metadata_from_dataset(
        dataset_path=dataset_path, all_obs_keys=all_obs_keys, verbose=False
    )
  
    if load_obs:
        obs_keys = shape_meta["all_obs_keys"]
    else:
        obs_keys = []
  
    dataset = SequenceDataset(
        hdf5_path=dataset_path,
        obs_keys=obs_keys,
        dataset_keys=["actions"],
        load_next_obs=False,
        frame_stack=frame_stack,
        seq_length=seq_len,
        obs_seq_length=obs_seq_len,
        pad_frame_stack=True,
        pad_seq_length=True,
        get_pad_mask=False,
        goal_mode=None,
        hdf5_cache_mode=hdf5_cache_mode,
        hdf5_use_swmr=False,
        hdf5_normalize_obs=None,
        filter_by_attribute=filter_key,
        few_demos=few_demos,
        n_demos=n_demos,
    )
    return dataset


class SequenceVLDataset(Dataset):
    """原始数据集类"""
  
    def __init__(self, sequence_dataset, task_emb, task_id):
        self.sequence_dataset = sequence_dataset
        self.task_emb = task_emb
        self.task_id = task_id
        self.n_demos = self.sequence_dataset.n_demos
        self.total_num_sequences = self.sequence_dataset.total_num_sequences

    def __len__(self):
        return len(self.sequence_dataset)

    def __getitem__(self, idx):
        return_dict = self.sequence_dataset.__getitem__(idx)
        return_dict["task_emb"] = self.task_emb
        return_dict["task_id"] = self.task_id
        return return_dict


class SequenceVLDatasetWithTrajectory(Dataset):
    """
    带轨迹加载的数据集类
  
    支持从独立的轨迹文件夹加载轨迹数据
  
    轨迹文件路径映射:
        原始数据: {data_prefix}/{suite}/{task_name}_demo.hdf5 -> data/demo_X
        轨迹数据: {traj_prefix}/{task_name}_demo/demo_X.hdf5 -> root/agentview/tracks
    """
  
    def __init__(
        self, 
        sequence_dataset, 
        task_emb, 
        task_id, 
        traj_folder,
        seq_len,
    ):
        self.sequence_dataset = sequence_dataset
        self.task_emb = task_emb
        self.task_id = task_id
        self.traj_folder = traj_folder
        self.seq_len = seq_len
      
        self.n_demos = self.sequence_dataset.n_demos
        self.total_num_sequences = self.sequence_dataset.total_num_sequences
      
        # 检查轨迹文件夹是否存在
        self.traj_available = os.path.exists(traj_folder)
        if self.traj_available:
            traj_files = [f for f in os.listdir(traj_folder) if f.endswith('.hdf5')]
            print(f"  [Trajectory] Found {len(traj_files)} files in: {traj_folder}")
        else:
            print(f"  [Trajectory] Not found: {traj_folder}, will use zero trajectories")
      
        # 缓存轨迹文件句柄
        self._traj_cache = {}
        
        # ========== 关键修复：正确获取 SequenceDataset 的内部映射 ==========
        # _index_to_demo_id: dict, maps index -> demo_id (string like "demo_0")
        # _demo_id_to_start_indices: dict, maps demo_id -> start index
        # _demo_id_to_demo_length: dict, maps demo_id -> demo length
        self._index_to_demo_id = self.sequence_dataset._index_to_demo_id
        self._demo_id_to_start_indices = self.sequence_dataset._demo_id_to_start_indices
        self._demo_id_to_demo_length = self.sequence_dataset._demo_id_to_demo_length
        
        # 获取 padding 设置
        self.pad_frame_stack = getattr(self.sequence_dataset, 'pad_frame_stack', True)
        self.n_frame_stack = getattr(self.sequence_dataset, 'n_frame_stack', 1)
        # ==================================================================
  
    def _get_demo_info(self, idx):
        """
        获取序列索引对应的 demo 信息
        
        这个方法模仿 SequenceDataset.get_item() 中的逻辑
      
        Returns:
            demo_idx: int, demo 编号 (数字，如 0, 1, 2...)
            index_in_demo: int, 在该 demo 中的起始位置
        """
        try:
            # ========== 关键修复 ==========
            # _index_to_demo_id[idx] 返回的是 demo_id 字符串（如 "demo_0"）
            # 不是元组！
            demo_id = self._index_to_demo_id[idx]
            
            # 获取该 demo 的起始索引
            demo_start_index = self._demo_id_to_start_indices[demo_id]
            
            # 计算在 demo 中的偏移（与 SequenceDataset.get_item 保持一致）
            # 如果不 pad frame stack，需要加上偏移
            demo_index_offset = 0 if self.pad_frame_stack else (self.n_frame_stack - 1)
            index_in_demo = idx - demo_start_index + demo_index_offset
            
            # 从 demo_id 字符串中提取数字（"demo_0" -> 0, "demo_15" -> 15）
            demo_idx = int(demo_id.split('_')[-1])
            
            return demo_idx, index_in_demo
            # ==============================
            
        except Exception as e:
            # 备选方案：简单估算
            try:
                n_demos = self.n_demos
                if n_demos > 0:
                    seqs_per_demo = max(1, len(self) // n_demos)
                    demo_idx = min(idx // seqs_per_demo, n_demos - 1)
                    start_idx = idx % seqs_per_demo
                    return demo_idx, start_idx
            except:
                pass
            
            return 0, 0
  
    def _load_trajectory(self, demo_idx, start_idx):
        """
        加载轨迹数据
      
        Args:
            demo_idx: demo 编号 (int)
            start_idx: 序列起始位置 (int)
          
        Returns:
            tracks: (seq_len, 1, 2) 轨迹坐标，归一化到 [0, 1]
            tracks_vis: (seq_len, 1) 可见性标志
        """
        if not self.traj_available:
            return self._get_zero_trajectory()
      
        traj_file_path = os.path.join(self.traj_folder, f"demo_{demo_idx}.hdf5")
      
        if not os.path.exists(traj_file_path):
            return self._get_zero_trajectory()
      
        try:
            # 使用缓存
            if traj_file_path not in self._traj_cache:
                self._traj_cache[traj_file_path] = h5py.File(traj_file_path, 'r')
          
            traj_file = self._traj_cache[traj_file_path]
          
            # 读取轨迹数据
            # 格式: (1, T, 1, 2) -> 我们需要 (seq_len, 1, 2)
            tracks_full = traj_file['root/agentview/tracks'][0]  # (T, 1, 2)
            vis_full = traj_file['root/agentview/vis'][0]  # (T, 1)
          
            T_full = tracks_full.shape[0]
          
            # 确保 start_idx 在有效范围内
            start_idx = max(0, min(start_idx, T_full - 1))
            
            # 计算实际范围
            end_idx = min(start_idx + self.seq_len, T_full)
            actual_len = end_idx - start_idx
          
            # 初始化输出
            tracks = np.zeros((self.seq_len, 1, 2), dtype=np.float32)
            tracks_vis = np.zeros((self.seq_len, 1), dtype=np.float32)
          
            # 填充数据
            if actual_len > 0:
                tracks[:actual_len] = tracks_full[start_idx:end_idx]
                tracks_vis[:actual_len] = vis_full[start_idx:end_idx]
          
            # 如果序列不完整，用最后一个有效位置填充
            if actual_len < self.seq_len and actual_len > 0:
                tracks[actual_len:] = tracks[actual_len - 1:actual_len]
                # vis 保持为 0（不可见）
          
            return tracks, tracks_vis
          
        except Exception as e:
            # 可选：打印错误信息用于调试
            # print(f"  [Warning] Failed to load trajectory from {traj_file_path}: {e}")
            return self._get_zero_trajectory()
  
    def _get_zero_trajectory(self):
        """返回零轨迹（用于轨迹不可用时）"""
        tracks = np.zeros((self.seq_len, 1, 2), dtype=np.float32)
        tracks_vis = np.zeros((self.seq_len, 1), dtype=np.float32)
        return tracks, tracks_vis
  
    def __len__(self):
        return len(self.sequence_dataset)
  
    def __getitem__(self, idx):
        # 获取原始数据
        return_dict = self.sequence_dataset.__getitem__(idx)
        return_dict["task_emb"] = self.task_emb
        return_dict["task_id"] = self.task_id
      
        # ========== 加载轨迹 ==========
        demo_idx, start_idx = self._get_demo_info(idx)
        tracks, tracks_vis = self._load_trajectory(demo_idx, start_idx)
      
        return_dict["tracks"] = tracks          # (seq_len, 1, 2)
        return_dict["tracks_vis"] = tracks_vis  # (seq_len, 1)
        # ====================================
      
        return return_dict
  
    def __del__(self):
        """清理缓存的文件句柄"""
        for f in self._traj_cache.values():
            try:
                f.close()
            except:
                pass


# ============================================================================
# 任务嵌入相关
# ============================================================================

def get_task_embs(task_embedding_format, descriptions):
    """获取任务嵌入"""
    logging.set_verbosity_error()

    if task_embedding_format == "bert":
        bert_path = "/home/dell/EASON1/questnew/bert-base-cased"
        tz = AutoTokenizer.from_pretrained(bert_path, clean_up_tokenization_spaces=True)
        model = AutoModel.from_pretrained(bert_path)
        tokens = tz(
            text=descriptions,
            add_special_tokens=True,
            max_length=25,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )
        task_embs = model(tokens["input_ids"], tokens["attention_mask"])[
            "pooler_output"
        ].detach()
        
    elif task_embedding_format == "gpt2":
        tz = AutoTokenizer.from_pretrained("gpt2")
        tz.pad_token = tz.eos_token
        model = AutoModel.from_pretrained("gpt2")
        tokens = tz(
            text=descriptions,
            add_special_tokens=True,
            max_length=25,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )
        task_embs = model(**tokens)["last_hidden_state"].detach()[:, -1]
        
    elif task_embedding_format == "clip":
        tz = AutoTokenizer.from_pretrained(
            "openai/clip-vit-base-patch32", 
            clean_up_tokenization_spaces=True
        )
        model = AutoModel.from_pretrained("openai/clip-vit-base-patch32")
        tokens = tz(
            text=descriptions,
            add_special_tokens=True,
            max_length=25,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )
        task_embs = model.get_text_features(**tokens).detach()
        
    elif task_embedding_format == "roberta":
        tz = AutoTokenizer.from_pretrained("roberta-base")
        tz.pad_token = tz.eos_token
        model = AutoModel.from_pretrained("roberta-base")
        tokens = tz(
            text=descriptions,
            add_special_tokens=True,
            max_length=25,
            padding="max_length",
            return_attention_mask=True,
            return_tensors="pt",
        )
        task_embs = model(**tokens)["pooler_output"].detach()
    
    else:
        raise ValueError(f"Unknown task embedding format: {task_embedding_format}")
  
    return task_embs
