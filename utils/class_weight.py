import json
import numpy as np
from collections import defaultdict

# ===================== 配置项（根据你的CMeeE标签调整） =====================
CMEEE_LABELS = [
    'O', 'B-DISEASE', 'I-DISEASE', 'B-SYMPTOM', 'I-SYMPTOM',
    'B-MEDICINE', 'I-MEDICINE', 'B-EXAMINATION', 'I-EXAMINATION',
    'B-ANATOMY', 'I-ANATOMY', 'B-TREATMENT', 'I-TREATMENT'
]
LABEL2ID = {label: idx for idx, label in enumerate(CMEEE_LABELS)}
ID2LABEL = {idx: label for idx, label in enumerate(CMEEE_LABELS)}


def count_cmeee_class_distribution(data_path):
    """
    统计CMeeE数据集各标签的出现次数
    :param data_path: CMeeE训练集路径（json格式）
    :return: 类别计数字典 {label_id: count}
    """
    label_count = defaultdict(int)

    with open(data_path, 'r', encoding='utf-8') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                # 初始化所有token标签为O
                text = data.get('text', '')
                labels = ['O'] * len(text)

                # 填充B-I标签（适配CMeeE标准json格式）
                ent_labels = data.get('label', {})
                for ent_type, ent_list in ent_labels.items():
                    ent_type_upper = ent_type.upper()
                    for start, end, _ in ent_list:
                        # 防止索引越界
                        if start >= len(text):
                            continue
                        labels[start] = f'B-{ent_type_upper}'
                        for i in range(start + 1, min(end, len(text))):
                            labels[i] = f'I-{ent_type_upper}'

                # 统计标签
                for label in labels:
                    label_id = LABEL2ID[label]
                    label_count[label_id] += 1
            except Exception as e:
                print(f"处理数据行失败: {e}")
                continue

    # 补全所有标签（避免0次）
    for idx in range(len(CMEEE_LABELS)):
        label_count[idx] = label_count.get(idx, 1)

    return label_count


def calculate_class_weights(label_counts, strategy="inverse_frequency"):
    """
    计算类别权重
    :param label_counts: 类别计数字典 {label_id: count}
    :param strategy: 权重策略
        - inverse_frequency: 1 / log(1 + count)（推荐）
        - sqrt_inverse: 1 / sqrt(count)
        - focal: (1 - p)^2 * inverse_frequency
    :return: 类别权重numpy数组 (num_classes,)
    """
    # 按标签ID排序
    counts = np.array([label_counts[idx] for idx in sorted(label_counts.keys())])
    total = counts.sum()

    # 权重计算逻辑
    if strategy == "inverse_frequency":
        weights = 1 / np.log(1.01 + counts)  # 1.01避免log(1)=0
    elif strategy == "sqrt_inverse":
        weights = 1 / np.sqrt(counts)
    elif strategy == "focal":
        p = counts / total
        focal = (1 - p) ** 2
        weights = focal * (1 / np.log(1.01 + counts))
    else:
        raise ValueError(f"不支持的权重策略：{strategy}")

    # 归一化（保证权重和为类别数，平衡整体损失）
    weights = weights / weights.sum() * len(counts)

    return weights.astype(np.float32)


def get_cmeee_class_weights(train_data_path, strategy="inverse_frequency"):
    """
    一站式获取CMeeE类别权重
    :param train_data_path: 训练集路径
    :param strategy: 权重策略
    :return: 类别权重numpy数组、类别计数字典
    """
    label_counts = count_cmeee_class_distribution(train_data_path)
    class_weights = calculate_class_weights(label_counts, strategy)

    # 打印日志（方便调试）
    print("===== CMeeE类别分布 =====")
    for idx in sorted(label_counts.keys()):
        print(f"{ID2LABEL[idx]:<15} 数量: {label_counts[idx]:<8} 权重: {class_weights[idx]:.4f}")

    return class_weights, label_counts