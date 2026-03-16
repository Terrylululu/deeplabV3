import torch
from torch import nn
import train_utils.distributed_utils as utils
import torch.nn.functional as F
from .dice_score import dice_loss

def criterion(inputs, target):
    losses = {}
    for name, x in inputs.items():
        # 忽略target中值为255的像素，255的像素是目标边缘或者padding填充
        losses[name] = nn.functional.cross_entropy(x, target, ignore_index=255)

    if len(losses) == 1:
        return losses['out']

    return losses['out'] + 0.5 * losses['aux']


import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """二分类Dice Loss"""

    def __init__(self, smooth=1e-6):
        """
        Args:
            smooth: 平滑系数，防止分母为0
        """
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, predictions, targets):
        """
        Args:
            predictions: 模型预测输出，形状为 [B, C, H, W] 或 [B, C, ...]
                        通常已经过sigmoid或softmax
            targets: 真实标签，形状为 [B, H, W] 或 [B, 1, H, W]，值为0或1
        Returns:
            dice_loss: Dice损失值
        """
        # 确保predictions是二维概率图（已经过sigmoid）
        # 如果使用BCEWithLogitsLoss，predictions是logits，需要先sigmoid
        if not torch.all((predictions >= 0) & (predictions <= 1)):
            predictions = torch.sigmoid(predictions)

        # 确保维度一致
        if targets.dim() == 3:  # [B, H, W]
            targets = targets.unsqueeze(1)  # 变为 [B, 1, H, W]

        # 展平张量
        predictions_flat = predictions.contiguous().view(-1)
        targets_flat = targets.contiguous().view(-1)

        # 计算交集和并集
        intersection = (predictions_flat * targets_flat).sum()
        union = predictions_flat.sum() + targets_flat.sum()

        # 计算Dice系数
        dice = (2. * intersection + self.smooth) / (union + self.smooth)

        # 返回Dice Loss
        return 1 - dice



def evaluate(model, data_loader, device, num_classes):
    model.eval()
    confmat = utils.ConfusionMatrix(num_classes)
    metric_logger = utils.MetricLogger(delimiter="  ")
    header = 'Test:'
    with torch.no_grad():
        for image, target in metric_logger.log_every(data_loader, 100, header):
            image, target = image.to(device), target.to(device)
            output = model(image)
            output = output['out']

            confmat.update(target.flatten(), output.argmax(1).flatten())

        confmat.reduce_from_all_processes()

    return confmat

criterion_dice=dice_loss
def train_one_epoch(model, optimizer, data_loader, device, epoch, lr_scheduler, print_freq=10, scaler=None,num_classes=2,dice=False):
    model.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(window_size=1, fmt='{value:.6f}'))
    header = 'Epoch: [{}]'.format(epoch)

    for image, target in metric_logger.log_every(data_loader, print_freq, header):
        image, target = image.to(device), target.to(device)
        with torch.cuda.amp.autocast(enabled=scaler is not None):
            output = model(image)
            if(dice):
                loss_dice = criterion_dice(output["out"],
                                           F.one_hot(target, num_classes).permute(0, 3, 1, 2).float(),multiclass=True)
                loss = criterion(output, target) + loss_dice
            else:
                loss = criterion(output, target)



        optimizer.zero_grad()
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        lr_scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        metric_logger.update(loss=loss.item(), lr=lr)

    return metric_logger.meters["loss"].global_avg, lr


def create_lr_scheduler(optimizer,
                        num_step: int,
                        epochs: int,
                        warmup=True,
                        warmup_epochs=1,
                        warmup_factor=1e-3):
    assert num_step > 0 and epochs > 0
    if warmup is False:
        warmup_epochs = 0

    def f(x):
        """
        根据step数返回一个学习率倍率因子，
        注意在训练开始之前，pytorch会提前调用一次lr_scheduler.step()方法
        """
        if warmup is True and x <= (warmup_epochs * num_step):
            alpha = float(x) / (warmup_epochs * num_step)
            # warmup过程中lr倍率因子从warmup_factor -> 1
            return warmup_factor * (1 - alpha) + alpha
        else:
            # warmup后lr倍率因子从1 -> 0
            # 参考deeplab_v2: Learning rate policy
            return (1 - (x - warmup_epochs * num_step) / ((epochs - warmup_epochs) * num_step)) ** 0.9

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=f)
