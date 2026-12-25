import torch
import torch.nn as nn

class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5, class_weights=None):
        """
        Args:
            smooth (float): 平滑项防止除零错误
            class_weights (list or None): 每个前景类别的权重列表，长度 = 总类别数 - 1
                例如：类别1权重=1.0, 类别2权重=2.0 → class_weights = [1.0, 2.0]
                如果为None，则使用等权重（全1）
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        self.class_weights = class_weights
        if class_weights is not None:
            # 确保权重长度与前景类别数匹配
            self.class_weights = torch.tensor(class_weights, dtype=torch.float32)
        else:
            # 默认等权重
            self.class_weights = None

    def forward(self, inputs, targets):
        # 将logits转换为概率
        probs = torch.softmax(inputs, dim=1)
        
        # 计算前景类别数量（不包括背景）
        num_classes = probs.shape[1] - 1  # 从1开始的类别数
        if self.class_weights is None:
            # 默认等权重
            weights = torch.ones(num_classes, device=inputs.device)
        else:
            # 检查权重长度是否匹配
            if len(self.class_weights) != num_classes:
                raise ValueError(f"Expected {num_classes} class weights, got {len(self.class_weights)}")
            weights = self.class_weights.to(inputs.device)
        
        dice = 0
        total_weight = 0  # 用于加权平均
        
        for c in range(1, probs.shape[1]):  # 跳过背景类（索引0）
            # 提取类别c的概率和标签
            prob_c = probs[:, c, ...]
            target_c = (targets == c).float()
            
            # 计算交集和并集
            intersection = (prob_c * target_c).sum()
            union = prob_c.sum() + target_c.sum()
            
            # 计算当前类别的Dice系数
            dice_c = (2. * intersection + self.smooth) / (union + self.smooth)
            
            # 应用类别权重
            weight = weights[c-1]  # c从1开始，权重索引从0开始
            dice += weight * dice_c
            total_weight += weight
        
        # 加权平均Dice系数
        dice = dice / total_weight if total_weight > 0 else 0
        return 1 - dice  # 返回Dice损失（0-1范围）

# 组合损失函数（Dice + 交叉熵）
class CombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5, ce_weight=0.5, class_weights=None):
        super(CombinedLoss, self).__init__()
        self.dice_loss = DiceLoss(class_weights=class_weights)  # 传递类别权重
        self.ce_loss = nn.CrossEntropyLoss()
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, inputs, targets):
        dice_loss = self.dice_loss(inputs, targets)
        ce_loss = self.ce_loss(inputs, targets.long())
        return self.dice_weight * dice_loss + self.ce_weight * ce_loss

