"""
改进的损失函数集合 - 用于提升模型性能
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FocalLoss(nn.Module):
    """
    Focal Loss - 解决类别不平衡问题
    论文: Focal Loss for Dense Object Detection
    """
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingCrossEntropy(nn.Module):
    """
    标签平滑交叉熵 - 防止过拟合，提升泛化能力
    """
    def __init__(self, smoothing=0.1):
        super(LabelSmoothingCrossEntropy, self).__init__()
        self.smoothing = smoothing
        
    def forward(self, pred, target):
        log_prob = F.log_softmax(pred, dim=1)
        weight = pred.new_ones(pred.size()) * self.smoothing / (pred.size(-1) - 1.)
        weight.scatter_(-1, target.unsqueeze(-1), (1. - self.smoothing))
        loss = (-weight * log_prob).sum(dim=-1).mean()
        return loss


class FocalLossWithLabelSmoothing(nn.Module):
    """
    结合Focal Loss和标签平滑
    """
    def __init__(self, alpha=1.0, gamma=2.0, smoothing=0.1):
        super(FocalLossWithLabelSmoothing, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.smoothing = smoothing
        
    def forward(self, inputs, targets):
        num_classes = inputs.size(1)
        log_probs = F.log_softmax(inputs, dim=1)
        
        # 标签平滑
        with torch.no_grad():
            true_dist = torch.zeros_like(log_probs)
            true_dist.fill_(self.smoothing / (num_classes - 1))
            true_dist.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        
        # Focal Loss
        ce_loss = -torch.sum(true_dist * log_probs, dim=1)
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        return focal_loss.mean()


class ContrastiveLoss(nn.Module):
    """
    对比学习损失 - 增强特征区分度
    用于实例级聚类
    """
    def __init__(self, temperature=0.07):
        super(ContrastiveLoss, self).__init__()
        self.temperature = temperature
        
    def forward(self, features, labels):
        """
        features: [N, D] 特征向量
        labels: [N] 标签
        """
        # 归一化特征
        features = F.normalize(features, dim=1)
        
        # 计算相似度矩阵
        similarity_matrix = torch.matmul(features, features.T) / self.temperature
        
        # 创建标签掩码
        labels = labels.contiguous().view(-1, 1)
        mask = torch.eq(labels, labels.T).float()
        
        # 移除对角线（自己与自己的相似度）
        logits_mask = torch.scatter(
            torch.ones_like(mask),
            1,
            torch.arange(mask.size(0)).view(-1, 1).to(mask.device),
            0
        )
        mask = mask * logits_mask
        
        # 计算对比损失
        exp_logits = torch.exp(similarity_matrix) * logits_mask
        log_prob = similarity_matrix - torch.log(exp_logits.sum(1, keepdim=True))
        
        # 只计算正样本对
        mean_log_prob_pos = (mask * log_prob).sum(1) / mask.sum(1)
        loss = -mean_log_prob_pos.mean()
        
        return loss


class CombinedLoss(nn.Module):
    """
    组合损失函数 - Bag-level + Instance-level + 对比学习
    """
    def __init__(self, bag_loss_fn, instance_loss_fn, contrastive_loss_fn=None,
                 bag_weight=0.7, instance_weight=0.2, contrastive_weight=0.1):
        super(CombinedLoss, self).__init__()
        self.bag_loss_fn = bag_loss_fn
        self.instance_loss_fn = instance_loss_fn
        self.contrastive_loss_fn = contrastive_loss_fn
        self.bag_weight = bag_weight
        self.instance_weight = instance_weight
        self.contrastive_weight = contrastive_weight
        
    def forward(self, bag_logits, bag_labels, instance_logits=None, 
                instance_labels=None, features=None):
        # Bag-level损失
        bag_loss = self.bag_loss_fn(bag_logits, bag_labels)
        
        # Instance-level损失
        instance_loss = 0.0
        if instance_logits is not None and instance_labels is not None:
            instance_loss = self.instance_loss_fn(instance_logits, instance_labels)
        
        # 对比学习损失
        contrastive_loss = 0.0
        if self.contrastive_loss_fn is not None and features is not None:
            contrastive_loss = self.contrastive_loss_fn(features, bag_labels)
        
        # 组合损失
        total_loss = (self.bag_weight * bag_loss + 
                     self.instance_weight * instance_loss +
                     self.contrastive_weight * contrastive_loss)
        
        return total_loss, {
            'bag_loss': bag_loss.item(),
            'instance_loss': instance_loss.item() if isinstance(instance_loss, torch.Tensor) else instance_loss,
            'contrastive_loss': contrastive_loss.item() if isinstance(contrastive_loss, torch.Tensor) else contrastive_loss
        }


class AdaptiveLoss(nn.Module):
    """
    自适应损失 - 根据训练阶段动态调整损失权重
    """
    def __init__(self, bag_loss_fn, instance_loss_fn, 
                 initial_bag_weight=0.7, final_bag_weight=0.9,
                 warmup_epochs=10):
        super(AdaptiveLoss, self).__init__()
        self.bag_loss_fn = bag_loss_fn
        self.instance_loss_fn = instance_loss_fn
        self.initial_bag_weight = initial_bag_weight
        self.final_bag_weight = final_bag_weight
        self.warmup_epochs = warmup_epochs
        self.current_epoch = 0
        
    def update_epoch(self, epoch):
        self.current_epoch = epoch
        
    def forward(self, bag_logits, bag_labels, instance_logits, instance_labels):
        # 动态调整权重
        if self.current_epoch < self.warmup_epochs:
            progress = self.current_epoch / self.warmup_epochs
            bag_weight = self.initial_bag_weight + (
                self.final_bag_weight - self.initial_bag_weight) * progress
        else:
            bag_weight = self.final_bag_weight
        
        bag_loss = self.bag_loss_fn(bag_logits, bag_labels)
        instance_loss = self.instance_loss_fn(instance_logits, instance_labels)
        
        total_loss = bag_weight * bag_loss + (1 - bag_weight) * instance_loss
        
        return total_loss, {
            'bag_loss': bag_loss.item(),
            'instance_loss': instance_loss.item(),
            'bag_weight': bag_weight
        }

