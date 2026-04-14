现在我参考的论文呢题目是Rethinking Latent Redundancy in Behavior Cloning: An Information Bottleneck Approach for Robot Manipulation    论文网址是https://arxiv.org/abs/2502.02853，代码网址是https://github.com/BaiShuanghao/BC-IB


现在我要做的是对于添加轨迹的quest方法进行改进，根据发现的问题进而引入互信息这个方法,下面是我从别的项目中借鉴过来的代码，现在我想要进行输入敏感性实验，请将下述的代码进行修改适配我的添加轨迹的quest方法。

实验 1：输入扰动敏感性实验（最直观）
核心思想： 如果模型的潜变量对任务无关的输入变化（如背景颜色、无关物体位置）非常敏感，那就证明潜变量中编码了大量冗余信息。一个理想的模型，其潜变量应该只对任务相关信息敏感。

# diagnosis_experiments/perturbation_sensitivity.py

import torch
import torch.nn.functional as F
import numpy as np
from collections import defaultdict

class PerturbationSensitivityAnalyzer:
    """
    扰动敏感性分析器：
    对输入的不同部分施加扰动，观察潜变量Z的变化程度。
    如果对任务无关扰动的变化大，说明Z包含大量冗余信息。
    """
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.model.eval()
    
    def extract_latent(self, data):
        """提取模型的潜变量 Z (即 SkillGPT decoder 的输出特征)"""
        with torch.no_grad():
            data = self.model.preprocess_input(data, train_mode=False)
            policy_inputs = self.model.get_policy_inputs(data)
            
            # 获取 skill indices 作为 tgt
            indices = self.model.autoencoder.get_indices(data["actions"]).long()
            start_tokens = torch.ones(
                (indices.shape[0], 1), device=self.device, dtype=torch.long
            ) * self.model.start_token
            x = torch.cat([start_tokens, indices[:, :-1]], dim=1)
            
            # 获取 SkillGPT 内部的潜变量
            logits, _ = self.model.policy_prior(
                tgt_indices=x,
                base_context=policy_inputs["base_context"],
                ref_video_memory=policy_inputs["ref_video_memory"],
                ref_video_mask=policy_inputs["ref_video_mask"]
            )
            # logits 投影前的特征更能反映潜变量质量
            # 这里用 logits 本身作为近似
            return logits, policy_inputs["base_context"]
    
    def compute_representation_shift(self, z_original, z_perturbed):
        """计算潜变量偏移量 (余弦距离 + L2距离)"""
        # 展平
        z_orig_flat = z_original.view(z_original.shape[0], -1)
        z_pert_flat = z_perturbed.view(z_perturbed.shape[0], -1)
        
        # 余弦相似度 (越接近1说明变化越小)
        cosine_sim = F.cosine_similarity(z_orig_flat, z_pert_flat, dim=-1).mean().item()
        
        # L2 距离
        l2_dist = torch.norm(z_orig_flat - z_pert_flat, dim=-1).mean().item()
        
        # 相对变化率
        relative_change = (l2_dist / (torch.norm(z_orig_flat, dim=-1).mean().item() + 1e-8))
        
        return {
            "cosine_similarity": cosine_sim,
            "l2_distance": l2_dist,
            "relative_change": relative_change
        }
    
    # =====================================================================
    # 扰动类型 1: 背景扰动 (任务无关 - 理想情况下Z不应变化)
    # =====================================================================
    def perturb_background(self, data, noise_std=0.1):
        """
        对图像的非物体区域添加噪声。
        简化版：对整张图像添加高斯噪声模拟背景变化。
        """
        perturbed_data = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                         for k, v in data.items()}
        
        for key in perturbed_data['obs']:
            if 'rgb' in key or 'image' in key:
                img = perturbed_data['obs'][key]
                noise = torch.randn_like(img) * noise_std
                perturbed_data['obs'][key] = torch.clamp(img + noise, 0, 1)
        
        return perturbed_data
    
    # =====================================================================
    # 扰动类型 2: 颜色扰动 (任务无关)
    # =====================================================================
    def perturb_color(self, data, brightness_shift=0.2):
        """改变图像整体亮度/色调，不改变空间结构"""
        perturbed_data = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                         for k, v in data.items()}
        
        for key in perturbed_data['obs']:
            if 'rgb' in key or 'image' in key:
                img = perturbed_data['obs'][key]
                shift = (torch.rand(1).item() - 0.5) * 2 * brightness_shift
                perturbed_data['obs'][key] = torch.clamp(img + shift, 0, 1)
        
        return perturbed_data
    
    # =====================================================================
    # 扰动类型 3: 本体感觉微扰 (任务相关 - Z应该有变化)
    # =====================================================================
    def perturb_proprioception(self, data, noise_std=0.05):
        """对关节状态/末端执行器位置添加小噪声"""
        perturbed_data = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                         for k, v in data.items()}
        
        for key in ['joint_states', 'ee_pos', 'gripper_states']:
            if key in perturbed_data['obs']:
                val = perturbed_data['obs'][key]
                noise = torch.randn_like(val) * noise_std
                perturbed_data['obs'][key] = val + noise
        
        return perturbed_data
    
    # =====================================================================
    # 扰动类型 4: 轨迹扰动 (如果已加入轨迹，任务高度相关)
    # =====================================================================
    def perturb_trajectory(self, data, noise_std=0.1):
        """对轨迹信息添加噪声"""
        perturbed_data = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                         for k, v in data.items()}
        
        if 'trajectory' in perturbed_data:
            traj = perturbed_data['trajectory']
            noise = torch.randn_like(traj) * noise_std
            perturbed_data['trajectory'] = traj + noise
        
        return perturbed_data
    
    def run_full_diagnosis(self, dataloader, num_batches=50):
        """
        运行完整的扰动敏感性诊断。
        
        期望结果（理想模型）：
        - 背景扰动 -> Z变化小 (cosine_sim ≈ 1.0)
        - 颜色扰动 -> Z变化小 (cosine_sim ≈ 1.0)  
        - 本体感觉扰动 -> Z变化中等
        - 轨迹扰动 -> Z变化大 (cosine_sim 显著下降)
        
        如果背景/颜色扰动也导致Z大幅变化 -> 证明存在冗余！
        """
        results = defaultdict(list)
        
        perturbation_configs = [
            ("background_noise_0.05", lambda d: self.perturb_background(d, 0.05)),
            ("background_noise_0.10", lambda d: self.perturb_background(d, 0.10)),
            ("background_noise_0.20", lambda d: self.perturb_background(d, 0.20)),
            ("color_shift_0.1", lambda d: self.perturb_color(d, 0.1)),
            ("color_shift_0.2", lambda d: self.perturb_color(d, 0.2)),
            ("proprioception_noise_0.05", lambda d: self.perturb_proprioception(d, 0.05)),
            ("proprioception_noise_0.10", lambda d: self.perturb_proprioception(d, 0.10)),
        ]
        
        for batch_idx, data in enumerate(dataloader):
            if batch_idx >= num_batches:
                break
            
            data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                    for k, v in data.items()}
            
            # 原始潜变量
            z_original, x_original = self.extract_latent(data)
            
            # 对每种扰动类型计算偏移量
            for name, perturb_fn in perturbation_configs:
                perturbed_data = perturb_fn(data)
                z_perturbed, _ = self.extract_latent(perturbed_data)
                shift = self.compute_representation_shift(z_original, z_perturbed)
                results[name].append(shift)
        
        # 汇总结果
        summary = {}
        for name, shifts in results.items():
            summary[name] = {
                "avg_cosine_sim": np.mean([s["cosine_similarity"] for s in shifts]),
                "avg_l2_dist": np.mean([s["l2_distance"] for s in shifts]),
                "avg_relative_change": np.mean([s["relative_change"] for s in shifts]),
            }
        
        return summary


def print_diagnosis_report(summary):
    """打印诊断报告"""
    print("=" * 80)
    print("  潜变量冗余诊断报告 - 输入扰动敏感性分析")
    print("=" * 80)
    print(f"{'扰动类型':<30} {'余弦相似度':>12} {'L2距离':>12} {'相对变化率':>12}")
    print("-" * 80)
    
    # 按相对变化率排序
    sorted_items = sorted(summary.items(), key=lambda x: x[1]["avg_relative_change"])
    
    for name, metrics in sorted_items:
        is_task_irrelevant = "background" in name or "color" in name
        marker = " ⚠️" if is_task_irrelevant and metrics["avg_relative_change"] > 0.05 else ""
        
        print(f"{name:<30} {metrics['avg_cosine_sim']:>12.4f} "
              f"{metrics['avg_l2_dist']:>12.4f} "
              f"{metrics['avg_relative_change']:>12.4f}{marker}")
    
    print("-" * 80)
    print("⚠️ = 任务无关扰动导致潜变量显著变化，表明存在信息冗余")
    print("=" * 80)
    
    # 冗余度评分
    bg_changes = [v["avg_relative_change"] for k, v in summary.items() 
                  if "background" in k or "color" in k]
    task_changes = [v["avg_relative_change"] for k, v in summary.items() 
                    if "proprioception" in k]
    
    if bg_changes and task_changes:
        redundancy_ratio = np.mean(bg_changes) / (np.mean(task_changes) + 1e-8)
        print(f"\n冗余度指标 (任务无关变化/任务相关变化): {redundancy_ratio:.4f}")
        if redundancy_ratio > 0.5:
            print("  -> 冗余度较高！模型对背景/颜色等无关信息过于敏感")
            print("  -> 建议引入 Information Bottleneck 进行特征压缩")
        else:
            print("  -> 冗余度较低，模型已较好地聚焦于任务相关信息")






实验 2：互信息 I(X,Z) 定量测量（最核心）
核心思想： 直接用 MINE 网络测量I(X,Z) 的数值大小。𝐼(𝑋,𝑍)
I(X,Z) 越大，说明潜变量保留了越多的输入信息（包括冗余信息）。

# diagnosis_experiments/mutual_information_measurement.py

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader

class MINEEstimator(nn.Module):
    """
    Mutual Information Neural Estimation (MINE)
    用于估计 I(X, Z) 的神经网络判别器
    """
    def __init__(self, x_dim, z_dim, hidden_dim=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(x_dim + z_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x, z):
        """
        x: (B, D_x) - 输入特征
        z: (B, D_z) - 潜变量特征
        """
        joint = torch.cat([x, z], dim=-1)
        return self.net(joint)


class MutualInformationDiagnostic:
    """
    互信息诊断工具：
    测量模型中 I(X, Z) 的大小，量化潜变量冗余程度。
    """
    def __init__(self, model, device, x_dim, z_dim):
        self.model = model
        self.device = device
        
        self.mine = MINEEstimator(x_dim, z_dim).to(device)
        self.mine_optimizer = torch.optim.Adam(self.mine.parameters(), lr=1e-4)
    
    def collect_xz_pairs(self, dataloader, num_batches=100):
        """
        从模型中收集 (X, Z) 对。
        X = base_context (融合后的输入特征)
        Z = SkillGPT decoder 输出 (潜变量)
        """
        all_x, all_z = [], []
        self.model.eval()
        
        with torch.no_grad():
            for batch_idx, data in enumerate(dataloader):
                if batch_idx >= num_batches:
                    break
                
                data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in data.items()}
                data = self.model.preprocess_input(data, train_mode=False)
                
                # 获取 X (base_context)
                policy_inputs = self.model.get_policy_inputs(data)
                x = policy_inputs["base_context"]  # (B, T_ctx, D)
                
                # 获取 Z (SkillGPT 输出)
                indices = self.model.autoencoder.get_indices(data["actions"]).long()
                start_tokens = torch.ones(
                    (indices.shape[0], 1), device=self.device, dtype=torch.long
                ) * self.model.start_token
                tgt = torch.cat([start_tokens, indices[:, :-1]], dim=1)
                
                logits, _ = self.model.policy_prior(
                    tgt_indices=tgt,
                    base_context=x,
                    ref_video_memory=policy_inputs["ref_video_memory"],
                    ref_video_mask=policy_inputs["ref_video_mask"]
                )
                z = logits  # (B, T_skill, vocab_size)
                
                # 展平为 2D
                x_flat = x.mean(dim=1)  # (B, D) 对时间维度取均值
                z_flat = z.mean(dim=1)  # (B, vocab_size)
                
                all_x.append(x_flat.cpu())
                all_z.append(z_flat.cpu())
        
        return torch.cat(all_x, dim=0), torch.cat(all_z, dim=0)
    
    def train_mine(self, X, Z, epochs=200, batch_size=256):
        """
        训练 MINE 网络来估算 I(X, Z)
        """
        dataset = torch.utils.data.TensorDataset(X, Z)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        mi_history = []
        
        for epoch in range(epochs):
            epoch_mi = []
            for x_batch, z_batch in loader:
                x_batch = x_batch.to(self.device)
                z_batch = z_batch.to(self.device)
                
                # 联合分布的得分
                t_joint = self.mine(x_batch, z_batch)
                
                # 边缘分布的得分 (打乱 Z)
                z_shuffled = z_batch[torch.randperm(z_batch.shape[0])]
                t_marginal = self.mine(x_batch, z_shuffled)
                
                # MINE 下界: E[T(x,z)] - log(E[exp(T(x,z'))])
                # 使用 EMA 技巧提高稳定性
                mi_lb = t_joint.mean() - torch.log(
                    torch.mean(torch.exp(t_marginal)) + 1e-8
                )
                
                # MINE 要最大化下界 -> 最小化负下界
                loss = -mi_lb
                
                self.mine_optimizer.zero_grad()
                loss.backward()
                self.mine_optimizer.step()
                
                epoch_mi.append(mi_lb.item())
            
            avg_mi = np.mean(epoch_mi)
            mi_history.append(avg_mi)
            
            if (epoch + 1) % 20 == 0:
                print(f"  MINE Epoch {epoch+1}/{epochs}, I(X,Z) ≈ {avg_mi:.4f}")
        
        return mi_history
    
    def run_diagnosis(self, dataloader, num_batches=100):
        """运行完整的互信息诊断"""
        print("=" * 60)
        print("  互信息 I(X, Z) 定量测量")
        print("=" * 60)
        
        # 1. 收集 (X, Z) 对
        print("[1/2] 收集模型的 (X, Z) 特征对...")
        X, Z = self.collect_xz_pairs(dataloader, num_batches)
        print(f"  收集到 {X.shape[0]} 个样本")
        print(f"  X 维度: {X.shape[-1]}, Z 维度: {Z.shape[-1]}")
        
        # 2. 训练 MINE
        print("[2/2] 训练 MINE 估计器...")
        mi_history = self.train_mine(X, Z)
        
        final_mi = np.mean(mi_history[-10:])  # 取最后10个epoch的平均
        
        print(f"\n最终估计: I(X, Z) ≈ {final_mi:.4f}")
        print(f"  -> I(X,Z) 值越大，潜变量中的冗余信息越多")
        
        if final_mi > 5.0:
            print(f"  -> ⚠️ 互信息较高，建议引入 IB 压缩")
        elif final_mi > 2.0:
            print(f"  -> 互信息中等，可以考虑适度压缩")
        else:
            print(f"  -> 互信息较低，冗余程度可接受")
        
        return final_mi, mi_history



实验 3：潜变量可视化实验（最直觉）
核心思想： 用 t-SNE/UMAP 将高维的潜变量𝑍投影到 2D，观察不同任务的样本是否能够清晰分开。如果不同任务的点混在一起 -> 说明𝑍中充斥着与任务无关的噪声信息。


# diagnosis_experiments/latent_visualization.py

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import umap

class LatentVisualizationDiagnostic:
    """
    潜变量可视化诊断：
    通过 t-SNE / UMAP 观察不同任务的潜变量分布。
    如果同一任务的点不聚集 -> 冗余严重。
    """
    def __init__(self, model, device):
        self.model = model
        self.device = device
    
    def collect_latents_with_labels(self, dataloader, num_batches=100):
        """收集潜变量及其对应的任务标签"""
        all_z = []
        all_task_labels = []
        all_timesteps = []
        
        self.model.eval()
        with torch.no_grad():
            for batch_idx, data in enumerate(dataloader):
                if batch_idx >= num_batches:
                    break
                
                data = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                        for k, v in data.items()}
                data = self.model.preprocess_input(data, train_mode=False)
                
                policy_inputs = self.model.get_policy_inputs(data)
                x = policy_inputs["base_context"]
                
                indices = self.model.autoencoder.get_indices(data["actions"]).long()
                start_tokens = torch.ones(
                    (indices.shape[0], 1), device=self.device, dtype=torch.long
                ) * self.model.start_token
                tgt = torch.cat([start_tokens, indices[:, :-1]], dim=1)
                
                logits, _ = self.model.policy_prior(
                    tgt_indices=tgt,
                    base_context=x,
                    ref_video_memory=policy_inputs["ref_video_memory"],
                    ref_video_mask=policy_inputs["ref_video_mask"]
                )
                
                z = logits.mean(dim=1).cpu().numpy()  # (B, vocab_size)
                all_z.append(z)
                
                # 获取任务标签
                task_names = data.get('task_description') or data.get('raw_language')
                if task_names is not None:
                    all_task_labels.extend(task_names)
                else:
                    all_task_labels.extend([f"unknown"] * z.shape[0])
        
        return np.concatenate(all_z, axis=0), all_task_labels
    
    def visualize(self, dataloader, save_path="latent_diagnosis.png", num_batches=100):
        """生成可视化诊断图"""
        print("收集潜变量...")
        Z, labels = self.collect_latents_with_labels(dataloader, num_batches)
        
        # 为标签分配颜色
        unique_labels = list(set(labels))
        label_to_idx = {l: i for i, l in enumerate(unique_labels)}
        color_indices = [label_to_idx[l] for l in labels]
        
        fig, axes = plt.subplots(1, 3, figsize=(24, 7))
        
        # ===== 子图1: PCA =====
        print("计算 PCA...")
        pca = PCA(n_components=2)
        Z_pca = pca.fit_transform(Z)
        scatter1 = axes[0].scatter(
            Z_pca[:, 0], Z_pca[:, 1], 
            c=color_indices, cmap='tab20', alpha=0.6, s=10
        )
        axes[0].set_title(f"PCA of Latent Z\n(Explained Var: {pca.explained_variance_ratio_.sum():.2%})")
        axes[0].set_xlabel("PC1")
        axes[0].set_ylabel("PC2")
        
        # ===== 子图2: t-SNE =====
        print("计算 t-SNE...")
        tsne = TSNE(n_components=2, perplexity=30, random_state=42)
        Z_tsne = tsne.fit_transform(Z)
        axes[1].scatter(
            Z_tsne[:, 0], Z_tsne[:, 1], 
            c=color_indices, cmap='tab20', alpha=0.6, s=10
        )
        axes[1].set_title("t-SNE of Latent Z")
        
        # ===== 子图3: UMAP =====
        print("计算 UMAP...")
        reducer = umap.UMAP(n_components=2, random_state=42)
        Z_umap = reducer.fit_transform(Z)
        axes[2].scatter(
            Z_umap[:, 0], Z_umap[:, 1], 
            c=color_indices, cmap='tab20', alpha=0.6, s=10
        )
        axes[2].set_title("UMAP of Latent Z")
        
        # 添加图例
        if len(unique_labels) <= 20:
            handles = [plt.scatter([], [], c=[plt.cm.tab20(label_to_idx[l] / len(unique_labels))], 
                       label=l[:30]) for l in unique_labels]
            fig.legend(handles=handles, loc='center right', bbox_to_anchor=(1.15, 0.5), fontsize=8)
        
        plt.suptitle("Latent Representation Diagnosis: Task Clustering Quality", fontsize=14)
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"可视化已保存到 {save_path}")
        
        # ===== 计算聚类质量指标 =====
        from sklearn.metrics import silhouette_score, calinski_harabasz_score
        
        if len(unique_labels) > 1:
            sil_score = silhouette_score(Z_tsne, color_indices)
            ch_score = calinski_harabasz_score(Z_tsne, color_indices)
            
            print(f"\n聚类质量指标:")
            print(f"  Silhouette Score: {sil_score:.4f} (越接近1越好, 越接近0说明任务间混淆)")
            print(f"  Calinski-Harabasz Score: {ch_score:.4f} (越大越好)")
            
            if sil_score < 0.2:
                print(f"  -> ⚠️ 聚类质量差！不同任务的潜变量严重混淆")
                print(f"  -> 说明潜变量中存在大量与任务无关的冗余信息")
            
            return sil_score, ch_score
        
        return None, None



但是当我采纳上述的Prefix-LM Mask，成功率为什么没有提升反而下降了

添加了Prefix-LM Mask的skill_gpt.py代码
from torch import nn
import torch
from torch.nn import functional as F
from positional_encodings.torch_encodings import PositionalEncoding1D, Summer
from quest.algos.utils.mlp_proj import MLPProj


class SkillGPT(nn.Module):
    def __init__(self,
                 action_dim,
                 start_token,
                 vocab_size,
                 block_size,
                 n_layer,
                 n_head,
                 n_embd,
                 attn_pdrop,
                 embd_pdrop,
                 beam_size, # value of k for top k sampling
                 temperature, # temperature for sampling
                 device,
                 ):
        super().__init__()
        self.action_dim = action_dim
        self.start_token = start_token
        self.block_size = block_size
        self.n_embd = n_embd
        self.beam_size = beam_size
        self.temperature = temperature
        self.device = device

        self.tok_emb = nn.Embedding(vocab_size+1, n_embd)
        self.add_positional_emb = Summer(PositionalEncoding1D(n_embd))
        self.decoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=n_embd,
                nhead=n_head,
                dim_feedforward=4*n_embd,
                dropout=attn_pdrop,
                activation='gelu',
                batch_first=True,
                norm_first=True
            ),
            num_layers=n_layer,
            enable_nested_tensor=False,
        )
        self.head = nn.Linear(n_embd, vocab_size)
        self.drop = nn.Dropout(embd_pdrop)
        self.lnf = nn.LayerNorm(n_embd)

    def _build_prefix_lm_mask(self, context_len, action_len, device):
        """
        Build a Prefix-LM attention mask for sequence [context, action]:
        1) context -> context: full attention
        2) action -> context: full attention
        3) action -> action: causal
        4) context -> action: disallowed
        """
        seq_len = context_len + action_len
        mask = torch.zeros((seq_len, seq_len), device=device, dtype=torch.bool)
        # Prevent context tokens from attending to action tokens.
        mask[:context_len, context_len:] = True
        # Causal mask over action tokens.
        action_causal = torch.triu(
            torch.ones((action_len, action_len), device=device, dtype=torch.bool),
            diagonal=1,
        )
        mask[context_len:, context_len:] = action_causal
        return mask

    def forward(self, idx, context):
        x = self.tok_emb(idx)
        x = self.add_positional_emb(x)
        x = torch.cat([context, x], dim=1)
        x = self.drop(x)
        mask = self._build_prefix_lm_mask(context.size(1), idx.size(1), x.device)
        x = self.decoder(x, mask=mask, is_causal=False)
        x = x[:, context.size(1):, :]
        x = self.lnf(x)
        logits = self.head(x)
        return logits
        
    def get_indices_top_k(self, context, codebook_size):
        x = torch.ones((context.shape[0], 1), device=self.device, dtype=torch.long) * self.start_token
        for i in range(self.block_size):
            if i == self.block_size-1:
                logits = self.forward(x, context)
                logits = logits[:,:,:codebook_size]
            else:
                logits = self.forward(x, context)
                logits = logits[:,:,:codebook_size]
            next_indices = top_k_sampling(logits[:,-1,:], self.beam_size, self.temperature)
            x = torch.cat([x, next_indices], dim=1)
        return x[:,1:]
    
def top_k_sampling(logits, k, temperature=1.0):
    # Apply temperature scaling
    scaled_logits = logits / temperature
    # Find the top k values and indices
    top_values, top_indices = torch.topk(scaled_logits, k, dim=-1)
    # Compute probabilities from top values
    top_probs = torch.softmax(top_values, dim=-1)
    # Sample token index from the filtered probabilities
    sampled_indices = torch.multinomial(top_probs, num_samples=1, replacement=True)
    # Map the sampled index back to the original logits tensor
    original_indices = top_indices.gather(-1, sampled_indices)
    return original_indices

我自己分析的原因如下：
原因一（最可能）：训练时 Context 长度固定，推理时 Context 长度变化导致位置编码错位
问题根源
在您的 forward 函数中：

<PYTHON>
def forward(self, idx, context):
    x = self.tok_emb(idx)
    x = self.add_positional_emb(x)      # Action token 的位置编码从 0 开始
    x = torch.cat([context, x], dim=1)  # 拼接后: [C0,C1,...,Cn, A0,A1,...,Am]
关键问题：Action token 在拼接之前就被打上了从 0 开始的位置编码，但它们在最终序列中的实际位置是从 context_len 开始的。

<TEXT>
实际序列位置:  0    1    2  |  3    4    5
              C0   C1   C2 |  A0   A1   A2
Action 被编码的位置:         |  0    1    2   ← 与实际位置不符！
原始代码为什么没问题：原来使用全局 Causal Mask 时，这个位置编码错位在一定程度上被掩盖了，因为 Transformer 通过注意力模式"隐式学习"了 Context 和 Action 之间的相对关系。改为 Prefix-LM Mask 后，模型对位置信息更加敏感，错位就暴露了。

修复方案
应该在 cat 之后统一打位置编码：

<PYTHON>
def forward(self, idx, context):
    x = self.tok_emb(idx)               # (B, T_act, E), 不加位置编码
    x = torch.cat([context, x], dim=1)  # (B, T_ctx + T_act, E)
    x = self.add_positional_emb(x)      # 统一在全局序列上打位置编码
    x = self.drop(x)
    mask = self._build_prefix_lm_mask(context.size(1), idx.size(1), x.device)
    x = self.decoder(x, mask=mask, is_causal=False)
    x = x[:, context.size(1):, :]
    x = self.lnf(x)
    logits = self.head(x)
    return logits
原因二：Context 本身也缺乏位置编码
在 quest.py 中组装 Context 时：

<PYTHON>
task_token = task_emb.unsqueeze(1)      # 无位置编码
context = torch.cat([task_token, obs_emb, traj_tokens], dim=1)
obs_emb 和 traj_tokens 在各自的编码器内部加过位置编码（从 0 开始），然后被拼接在一起形成 Context。这导致：

<TEXT>
Context 的实际结构:    [Task | Obs(0..T) | Traj(0..T)]
Context 的位置编码:    [ 无  |    0..T   |    0..T   ]  ← Obs 和 Traj 位置编码完全重叠！
在原始 Causal Mask 下，Transformer 可以用掩码的相对位置来区分 Obs 和 Traj。但改为 Prefix-LM Mask 后，Context 内部完全双向，Transformer 只能依赖位置编码来区分，而此时 Obs 和 Traj 的位置编码完全一样，模型无法区分二者。

修复方案
在 quest.py 中，拼接 Context 之后统一在全局坐标系上打一次位置编码，同时为不同模态添加类型嵌入：

<PYTHON>
class QueST(ChunkPolicy):
    def __init__(self, ...):
        super().__init__(**kwargs)
        ...
        # 为每种模态添加可学习的类型嵌入
        self.task_type_emb = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.obs_type_emb  = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.traj_type_emb = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.ctx_pos_emb   = Summer(PositionalEncoding1D(embed_dim))
    def get_context(self, data, train_mode):
        obs_emb  = self.obs_encode(data)          # (B, T_obs, E)
        task_emb = self.get_task_emb(data)
        task_token = task_emb.unsqueeze(1)        # (B, 1, E)
        # 加模态类型嵌入
        task_token = task_token + self.task_type_emb
        obs_emb    = obs_emb    + self.obs_type_emb
        context_tokens = [task_token, obs_emb]
        if self.traj_encoder is not None:
            traj_tokens = ...
            traj_tokens = traj_tokens + self.traj_type_emb
            context_tokens.append(traj_tokens)
        context = torch.cat(context_tokens, dim=1)
        context = self.ctx_pos_emb(context)       # 统一打全局位置编码
        return context

致命原因 1：前向信息泄露（Obs 偷看了未来的 GT 轨迹）
在原本的（错误的）全局因果掩码 (Causal Mask) 下，序列拼接顺序是：
[Task, Obs, Traj, Actions]
因为严格的下三角掩码，Obs 只能看到它自己和 Task，它绝对看不到排在它后面的 Traj。

当您换成 Prefix-LM Mask 后，Context 内部变成了全双工（全向）注意力。这意味着：

Obs 的每一个 Token，现在可以通过 Self-Attention 看到完整的 Traj (轨迹)。
在您的 YAML 配置中，训练时使用的是真实轨迹 (traj_pred_in_train_prob: 0.0)。
灾难发生： 模型发现，Traj（未来轨迹）里包含了完美通关的答案！于是，Transformer 会变得“懒惰”，它不再费劲去从 Obs (图像/状态) 中提取特征，而是直接把 Traj 的特征复制到 Obs 的表示中。
推理时崩溃： 到了测试环境，没有真实的 Traj 了，只能靠 Predictor 预测一个有误差的轨迹。此时模型因为在训练时根本没有好好学过怎么看 Obs，面对不完美的预测轨迹直接不知所措，导致动作崩溃。
致命原因 2：位置编码 (PE) 碰撞，Transformer 变成了“词袋模型”
在原本的全局因果掩码下，模型被迫从左到右阅读，掩码本身提供了极强的“相对位置”归纳偏置。
但在 Prefix-LM 下，Context 内不再有因果限制。Transformer 完全依赖 Positional Encoding (PE) 来判断先后顺序。

看看您的代码逻辑：

obs_emb 可能有自己的空间/时间位置编码。
traj_tokens 在 TrajectoryEncoder 里加了一次从 0 开始的位置编码。
Actions 在 SkillGPT 里加了一次从 0 开始的位置编码。 这三段拼在一起 [Task, Obs, Traj]，内部的位置编码是重叠且冲突的！ 在全向注意力下，Transformer 根本分不清哪个 Token 是前面的 Obs，哪个是后面的 Traj，导致上下文逻辑混乱。
🚀 终极解决方案
要保留 Prefix-LM 的优势（让过去的历史充分交互），同时避免“偷看未来”和“位置混乱”，您需要做以下两步修改：

方案一：设计更精细的“阶梯型” Prefix Mask (推荐)
我们需要在 Context 内部再做一层隔离：允许同模态内部全双工，但严禁靠前的信息偷看靠后的“未来/特权”信息。
具体规则：

Obs 可以全双工看 Obs 和 Task，但绝对不能看 Traj。
Traj 可以全双工看 Traj、Obs、Task。
Action 是因果的，且可以看到前面的所有内容。
在 SkillGPT 中修改 Mask 生成函数，您需要在 forward 时传入各段的长度：


    def _build_strict_prefix_mask(self, task_len, obs_len, traj_len, action_len, device):
        """
        阶梯型 Prefix Mask，防止 Obs 偷看 Traj (信息泄露)
        """
        seq_len = task_len + obs_len + traj_len + action_len
        mask = torch.zeros((seq_len, seq_len), device=device)
        
        c_task = task_len
        c_obs = c_task + obs_len
        c_traj = c_obs + traj_len # 这也是 context 的总长
        
        # 1. 任何 Token 都不能看 Action (除了 Action 自己)
        mask[:c_traj, c_traj:] = float('-inf')
        
        # 2. 核心防泄漏：Task 和 Obs 绝对不能看 Traj！
        if traj_len > 0:
            mask[:c_obs, c_obs:c_traj] = float('-inf')
            
        # 3. Action 之间的因果掩码
        action_causal = torch.triu(
            torch.full((action_len, action_len), float('-inf'), device=device),
            diagonal=1,
        )
        mask[c_traj:, c_traj:] = action_causal
        
        return mask

    # 对应的 forward 修改：
    def forward(self, idx, task_emb, obs_emb, traj_emb):
        # 组装 context 和 action
        context = torch.cat([task_emb, obs_emb, traj_emb], dim=1) if traj_emb is not None else torch.cat([task_emb, obs_emb], dim=1)
        
        x = self.tok_emb(idx)
        x = self.add_positional_emb(x)
        
        # === 修复位置编码问题 (给 Context 加上全局顺序) ===
        # 这里最简单的做法是给拼接后的全局序列重新打一次 Positional Encoding
        # 或者至少加上 Modality Embedding (模态区分)
        
        x_full = torch.cat([context, x], dim=1)
        x_full = self.drop(x_full)
        
        traj_len = traj_emb.size(1) if traj_emb is not None else 0
        mask = self._build_strict_prefix_mask(
            task_emb.size(1), obs_emb.size(1), traj_len, idx.size(1), x_full.device
        )
        
        out = self.decoder(x_full, mask=mask, is_causal=False)
        out = out[:, context.size(1):, :]
        out = self.lnf(out)
        logits = self.head(out)
        return logits

