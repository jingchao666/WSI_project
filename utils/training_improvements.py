"""
训练策略改进工具
"""
import torch
import torch.nn as nn
import numpy as np
from torch.optim.lr_scheduler import CosineAnnealingLR, ReduceLROnPlateau, OneCycleLR


class HardNegativeMining:
    """
    难样本挖掘 - 关注难以分类的样本
    """
    def __init__(self, ratio=0.3):
        self.ratio = ratio
        
    def mine_hard_negatives(self, attention_scores, labels, k_sample=8):
        """
        挖掘难负样本 - 选择注意力分数高但标签为负的样本
        """
        device = attention_scores.device
        hard_negatives = []
        
        for i, (attn, label) in enumerate(zip(attention_scores, labels)):
            if label == 0:  # 负样本
                # 选择注意力分数最高的负样本（这些是容易混淆的）
                num_hard = int(len(attn) * self.ratio)
                hard_ids = torch.topk(attn, num_hard)[1]
                hard_negatives.extend(hard_ids.cpu().numpy())
        
        return hard_negatives


class LearningRateScheduler:
    """
    学习率调度器集合
    """
    @staticmethod
    def get_cosine_scheduler(optimizer, T_max, eta_min=1e-6):
        """余弦退火调度"""
        return CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
    
    @staticmethod
    def get_plateau_scheduler(optimizer, mode='max', factor=0.5, patience=5):
        """基于验证指标的平台调度"""
        return ReduceLROnPlateau(optimizer, mode=mode, factor=factor, 
                                 patience=patience, verbose=True)
    
    @staticmethod
    def get_onecycle_scheduler(optimizer, max_lr, epochs, steps_per_epoch):
        """OneCycle学习率策略"""
        return OneCycleLR(optimizer, max_lr=max_lr, epochs=epochs,
                         steps_per_epoch=steps_per_epoch)


class MixupAugmentation:
    """
    Mixup数据增强 - 提升模型泛化能力
    对于MIL任务，可以在bag级别进行mixup
    """
    def __init__(self, alpha=0.2):
        self.alpha = alpha
        
    def mixup_bags(self, bag1, bag2, label1, label2):
        """
        混合两个bag的特征
        bag1, bag2: [N, D] 特征矩阵
        """
        lam = np.random.beta(self.alpha, self.alpha)
        
        # 确保两个bag有相同的特征维度
        min_size = min(bag1.size(0), bag2.size(0))
        bag1 = bag1[:min_size]
        bag2 = bag2[:min_size]
        
        mixed_bag = lam * bag1 + (1 - lam) * bag2
        mixed_label = lam * label1 + (1 - lam) * label2
        
        return mixed_bag, mixed_label, lam


class FeatureAugmentation:
    """
    特征增强 - 在特征空间进行数据增强
    """
    def __init__(self, noise_std=0.1, dropout_prob=0.1):
        self.noise_std = noise_std
        self.dropout_prob = dropout_prob
        
    def add_noise(self, features):
        """添加高斯噪声"""
        noise = torch.randn_like(features) * self.noise_std
        return features + noise
    
    def feature_dropout(self, features):
        """特征dropout"""
        mask = torch.rand_like(features) > self.dropout_prob
        return features * mask
    
    def mixup_features(self, features1, features2, alpha=0.2):
        """特征mixup"""
        lam = np.random.beta(alpha, alpha)
        min_size = min(features1.size(0), features2.size(0))
        mixed = lam * features1[:min_size] + (1 - lam) * features2[:min_size]
        return mixed, lam


class GradientAccumulation:
    """
    梯度累积 - 模拟更大的batch size
    """
    def __init__(self, accumulation_steps=4):
        self.accumulation_steps = accumulation_steps
        self.step_count = 0
        
    def should_update(self):
        """判断是否应该更新参数"""
        self.step_count += 1
        return self.step_count % self.accumulation_steps == 0
    
    def reset(self):
        """重置计数器"""
        self.step_count = 0


class EMA:
    """
    指数移动平均 - 提升模型稳定性
    """
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        
    def register(self):
        """注册模型参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()
    
    def update(self):
        """更新EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                new_average = (1.0 - self.decay) * param.data + self.decay * self.shadow[name]
                self.shadow[name] = new_average.clone()
    
    def apply_shadow(self):
        """应用EMA参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow
                self.backup[name] = param.data
                param.data = self.shadow[name]
    
    def restore(self):
        """恢复原始参数"""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup
                param.data = self.backup[name]
        self.backup = {}

