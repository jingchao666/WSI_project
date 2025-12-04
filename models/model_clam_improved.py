"""
改进版CLAM模型 - 包含多种架构增强
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class MultiHeadAttention(nn.Module):
    """多头注意力机制 - 增强特征表达能力"""
    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, N, D = x.shape
        # x: [B, N, D] -> [B, N, num_heads, head_dim]
        q = self.q_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.head_dim)
        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 应用注意力权重
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(out)
        return out, attn_weights.mean(dim=1)  # 返回平均注意力权重


class ResidualAttentionBlock(nn.Module):
    """带残差连接的注意力块"""
    def __init__(self, embed_dim=512, num_heads=8, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(embed_dim, num_heads, dropout)
        self.norm1 = nn.LayerNorm(embed_dim)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        # 残差连接 + 层归一化
        attn_out, attn_weights = self.attention(self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class Improved_Attn_Net_Gated(nn.Module):
    """改进的门控注意力网络 - 更深层 + 残差连接"""
    def __init__(self, L=1024, D=256, dropout=0.25, n_classes=1, use_residual=True):
        super().__init__()
        self.use_residual = use_residual
        
        # 特征投影层
        self.feature_proj = nn.Sequential(
            nn.Linear(L, D),
            nn.LayerNorm(D),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # 门控注意力分支
        self.attention_a = nn.Sequential(
            nn.Linear(D, D),
            nn.LayerNorm(D),
            nn.Tanh(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        )
        
        self.attention_b = nn.Sequential(
            nn.Linear(D, D),
            nn.LayerNorm(D),
            nn.Sigmoid(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        )
        
        self.attention_c = nn.Linear(D, n_classes)
        
    def forward(self, x):
        h = self.feature_proj(x)
        a = self.attention_a(h)
        b = self.attention_b(h)
        A = a.mul(b)  # 门控机制
        if self.use_residual:
            A = A + h  # 残差连接
        A = self.attention_c(A)
        return A, h


class CLAM_SB_Improved(nn.Module):
    """改进版CLAM_SB - 包含多种增强"""
    def __init__(self, gate=True, size_arg="small", dropout=0.25, k_sample=8, 
                 n_classes=2, instance_loss_fn=nn.CrossEntropyLoss(), 
                 subtyping=False, embed_dim=1024, use_transformer=False,
                 num_heads=8, use_focal_loss=False):
        super().__init__()
        self.size_dict = {"small": [embed_dim, 512, 256], "big": [embed_dim, 512, 384]}
        size = self.size_dict[size_arg]
        self.use_transformer = use_transformer
        self.use_focal_loss = use_focal_loss
        
        # 特征投影层
        fc = [nn.Linear(size[0], size[1]), nn.LayerNorm(size[1]), nn.ReLU(), nn.Dropout(dropout)]
        
        if use_transformer:
            # 使用Transformer风格的注意力
            self.transformer_blocks = nn.ModuleList([
                ResidualAttentionBlock(size[1], num_heads, dropout) 
                for _ in range(2)  # 2层Transformer块
            ])
            attention_net = Improved_Attn_Net_Gated(L=size[1], D=size[2], 
                                                    dropout=dropout, n_classes=1)
        else:
            if gate:
                attention_net = Improved_Attn_Net_Gated(L=size[1], D=size[2], 
                                                        dropout=dropout, n_classes=1)
            else:
                attention_net = Attn_Net(L=size[1], D=size[2], dropout=dropout, n_classes=1)
        
        fc.append(attention_net)
        self.attention_net = nn.Sequential(*fc)

        if isinstance(attention_net, Improved_Attn_Net_Gated):
            self.attn_feat_dim = size[2]
        else:
            self.attn_feat_dim = size[1]
        
        # 分类器 - 使用更深的网络
        self.classifiers = nn.Sequential(
            nn.Linear(self.attn_feat_dim, self.attn_feat_dim // 2),
            nn.LayerNorm(self.attn_feat_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(self.attn_feat_dim // 2, n_classes)
        )
        
        # 实例分类器
        instance_classifiers = [
            nn.Sequential(
                nn.Linear(self.attn_feat_dim, self.attn_feat_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(self.attn_feat_dim // 2, 2)
            ) for i in range(n_classes)
        ]
        self.instance_classifiers = nn.ModuleList(instance_classifiers)
        
        self.k_sample = k_sample
        self.instance_loss_fn = instance_loss_fn
        self.n_classes = n_classes
        self.subtyping = subtyping
        
    @staticmethod
    def create_positive_targets(length, device):
        return torch.full((length,), 1, device=device).long()
    
    @staticmethod
    def create_negative_targets(length, device):
        return torch.full((length,), 0, device=device).long()
    
    def inst_eval(self, A, h, classifier):
        device = h.device
        if len(A.shape) == 1:
            A = A.view(1, -1)
        top_p_ids = torch.topk(A, self.k_sample)[1][-1]
        top_p = torch.index_select(h, dim=0, index=top_p_ids)
        top_n_ids = torch.topk(-A, self.k_sample, dim=1)[1][-1]
        top_n = torch.index_select(h, dim=0, index=top_n_ids)
        p_targets = self.create_positive_targets(self.k_sample, device)
        n_targets = self.create_negative_targets(self.k_sample, device)
        
        all_targets = torch.cat([p_targets, n_targets], dim=0)
        all_instances = torch.cat([top_p, top_n], dim=0)
        logits = classifier(all_instances)
        all_preds = torch.topk(logits, 1, dim=1)[1].squeeze(1)
        instance_loss = self.instance_loss_fn(logits, all_targets)
        return instance_loss, all_preds, all_targets
    
    def inst_eval_out(self, A, h, classifier):
        device = h.device
        if len(A.shape) == 1:
            A = A.view(1, -1)
        top_p_ids = torch.topk(A, self.k_sample)[1][-1]
        top_p = torch.index_select(h, dim=0, index=top_p_ids)
        p_targets = self.create_negative_targets(self.k_sample, device)
        logits = classifier(top_p)
        p_preds = torch.topk(logits, 1, dim=1)[1].squeeze(1)
        instance_loss = self.instance_loss_fn(logits, p_targets)
        return instance_loss, p_preds, p_targets
    
    def forward(self, h, label=None, instance_eval=False, return_features=False, attention_only=False):
        # 如果使用Transformer，先通过Transformer块
        if self.use_transformer:
            # h: [N, D] -> [1, N, D]
            h_transformed = h.unsqueeze(0)
            for transformer_block in self.transformer_blocks:
                h_transformed, _ = transformer_block(h_transformed)
            h = h_transformed.squeeze(0)
        
        # 注意力网络
        A, h_attn = self.attention_net(h)
        A = torch.transpose(A, 1, 0)  # KxN
        
        if attention_only:
            return A
        
        A_raw = A
        A = F.softmax(A, dim=1)  # softmax over N
        
        # 实例级评估
        if instance_eval:
            total_inst_loss = 0.0
            all_preds = []
            all_targets = []
            inst_labels = F.one_hot(label, num_classes=self.n_classes).squeeze()
            
            for i in range(len(self.instance_classifiers)):
                inst_label = inst_labels[i].item()
                classifier = self.instance_classifiers[i]
                if inst_label == 1:
                    instance_loss, preds, targets = self.inst_eval(A, h_attn, classifier)
                    all_preds.extend(preds.cpu().numpy())
                    all_targets.extend(targets.cpu().numpy())
                else:
                    if self.subtyping:
                        instance_loss, preds, targets = self.inst_eval_out(A, h_attn, classifier)
                        all_preds.extend(preds.cpu().numpy())
                        all_targets.extend(targets.cpu().numpy())
                    else:
                        continue
                total_inst_loss += instance_loss
            
            if self.subtyping:
                total_inst_loss /= len(self.instance_classifiers)
        
        # 特征聚合
        M = torch.mm(A, h_attn)
        logits = self.classifiers(M)
        Y_hat = torch.topk(logits, 1, dim=1)[1]
        Y_prob = F.softmax(logits, dim=1)
        
        if instance_eval:
            results_dict = {
                'instance_loss': total_inst_loss,
                'inst_labels': np.array(all_targets),
                'inst_preds': np.array(all_preds)
            }
        else:
            results_dict = {}
        
        if return_features:
            results_dict.update({'features': M})
        
        return logits, Y_prob, Y_hat, A_raw, results_dict


# 保持原始Attn_Net用于兼容性
class Attn_Net(nn.Module):
    def __init__(self, L=1024, D=256, dropout=False, n_classes=1):
        super(Attn_Net, self).__init__()
        self.module = [
            nn.Linear(L, D),
            nn.Tanh()]
        if dropout:
            self.module.append(nn.Dropout(0.25))
        self.module.append(nn.Linear(D, n_classes))
        self.module = nn.Sequential(*self.module)
    
    def forward(self, x):
        return self.module(x), x

