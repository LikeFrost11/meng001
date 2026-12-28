
import torch
from tqdm import tqdm


@torch.inference_mode()
def evaluate(net, dataloader, device, amp):

    # 保存模型原来的训练状态
    was_training = net.training
    net.eval()

    # 累计 TP、FP、FN、TN
    TP = 0
    FP = 0
    FN = 0
    TN = 0

    num_val_batches = len(dataloader)

    # 处理设备类型
    device_type = device.type if isinstance(device, torch.device) else torch.device(device).type

    if device_type == 'mps':
        device_type = 'cpu'

    try:
        with torch.autocast(device_type, enabled=amp):

            for batch in tqdm(
                dataloader,
                total=num_val_batches,
                desc='Validation round',
                unit='batch',
                leave=False
            ):

                image = batch['image']
                mask_true = batch['mask']

                # 数据移动到指定设备
                image = image.to(
                    device=device,
                    dtype=torch.float32,
                    memory_format=torch.channels_last
                )

                mask_true = mask_true.to(
                    device=device,
                    dtype=torch.long
                )

                # 如果真实标签为 [B, 1, H, W]，去除单通道维度
                if mask_true.ndim == 4 and mask_true.shape[1] == 1:
                    mask_true = mask_true.squeeze(1)

                # 模型预测
                mask_pred = net(image)

                # 二分类：单通道输出
                if net.n_classes == 1:

                    pred = (torch.sigmoid(mask_pred[:, 0]) > 0.5).long()

                # 二分类：双通道输出
                elif net.n_classes == 2:

                    pred = mask_pred.argmax(dim=1)

                else:
                    raise ValueError(
                        "当前 evaluate 函数仅支持二分类分割（n_classes=1 或 2）"
                    )

                # 真实标签转换为二值类别
                true = (mask_true == 1).long()

                # 预测结果转换为二值类别
                pred = (pred == 1).long()

                # 计算混淆矩阵中的四个指标
                TP += ((pred == 1) & (true == 1)).sum().item()
                FP += ((pred == 1) & (true == 0)).sum().item()
                FN += ((pred == 0) & (true == 1)).sum().item()
                TN += ((pred == 0) & (true == 0)).sum().item()

    finally:
        # 恢复模型调用前的状态
        if was_training:
            net.train()

    # 计算评价指标
    eps = 1e-8

    dice = (2 * TP) / (2 * TP + FP + FN + eps)

    iou = TP / (TP + FP + FN + eps)

    precision = TP / (TP + FP + eps)

    recall = TP / (TP + FN + eps)

    accuracy = (TP + TN) / (TP + TN + FP + FN + eps)

    return {
        'Dice': dice,
        'IoU': iou,
        'Precision': precision,
        'Recall': recall,
        'Accuracy': accuracy
    }
