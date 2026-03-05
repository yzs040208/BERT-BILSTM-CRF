import re
import json
import random
from collections import defaultdict, Counter

# ===================== 核心配置（已优化小类别扩充参数） =====================
# 数据路径（替换为你的实际路径）
RAW_TRAIN_PATH = "./data/cmee/ori_data/CMeEE_train.json"
RAW_DEV_PATH = "./data/cmee/ori_data/CMeEE_dev.json"
OUTPUT_TRAIN_PATH = "./data/cmee/ori_data/train_processed.json"
OUTPUT_DEV_PATH = "./data/cmee/ori_data/dev_processed.json"

# 小类别定义
MINOR_CLASSES = ["equ", "ite", "dep"]

# 【核心调整1】提高小类别目标占比
MINORITY_TARGET_RATIO = {
    "equ": 0.04,  # 设备：目标4%（原3%）
    "ite": 0.07,  # 物品：目标7%（原6%）
    "dep": 0.03  # 科室：目标3%（原2%）
}

# 【核心调整2】提高最大扩充倍数（针对极小样本）
MAX_AUG_MULTIPLE = {
    "equ": 12,  # 设备：最多12倍（原8倍）
    "ite": 6,  # 物品：最多6倍（原4倍）
    "dep": 15  # 科室：最多15倍（原10倍）
}

# 【核心调整3】补充更多小类别实体同义词（大幅提升增强多样性）
MEDICAL_SYNONYM = {
    # equ（医疗设备）- 新增10+高频设备
    "CT机": ["CT扫描仪", "螺旋CT机", "计算机断层扫描机"],
    "呼吸机": ["人工呼吸机", "无创呼吸机", "有创呼吸机", "呼吸机设备"],
    "心电图仪": ["心电监护仪", "心电图机", "心电检测仪"],
    "血糖仪": ["血糖测试仪", "血糖检测仪", "家用血糖仪"],
    "血压计": ["电子血压计", "水银血压计", "血压测量仪"],
    "核磁共振仪": ["MRI仪", "核磁扫描仪", "磁共振成像仪"],
    "B超机": ["超声诊断仪", "医用B超机", "彩色B超机"],
    "输液泵": ["医用输液泵", "智能输液泵"],
    "除颤仪": ["心脏除颤仪", "自动体外除颤仪"],
    "雾化器": ["医用雾化器", "压缩式雾化器"],
    "监护仪": ["多参数监护仪", "生命体征监护仪"],
    "血液分析仪": ["血常规分析仪", "全自动血液分析仪"],
    # ite（医疗物品）- 新增10+高频物品
    "口罩": ["医用口罩", "N95口罩", "外科口罩", "一次性口罩"],
    "棉签": ["医用棉签", "无菌棉签", "消毒棉签"],
    "输液管": ["一次性输液管", "医用输液管", "中心静脉导管"],
    "注射器": ["无菌注射器", "一次性注射器", "胰岛素注射器"],
    "导尿管": ["医用导尿管", "硅胶导尿管", "留置导尿管"],
    "纱布": ["医用纱布", "无菌纱布", "脱脂纱布"],
    "手套": ["医用手套", "无菌手套", "乳胶手套"],
    "体温计": ["水银体温计", "电子体温计", "红外体温计"],
    "输液袋": ["医用输液袋", "一次性输液袋"],
    "止血带": ["医用止血带", "乳胶止血带"],
    "压舌板": ["医用压舌板", "一次性压舌板"],
    # dep（科室）- 新增10+高频科室
    "呼吸科": ["呼吸内科", "呼吸与危重症医学科", "肺病科"],
    "心内科": ["心血管内科", "心脏内科", "心内科"],
    "神经内科": ["神经科", "脑病科", "神经内科"],
    "消化内科": ["消化科", "脾胃科", "消化内科"],
    "骨科": ["骨外科", "创伤骨科", "关节骨科"],
    "急诊科": ["急诊内科", "急诊外科", "急诊科"],
    "儿科": ["小儿科", "儿童内科", "新生儿科"],
    "内分泌科": ["内分泌专科", "糖尿病专科"],
    "肾内科": ["肾脏内科", "肾病科"],
    "肿瘤科": ["肿瘤内科", "肿瘤外科"]
}

# 所有实体类型
ENTITY_TYPES = ["bod", "dis", "dru", "equ", "ite", "mic", "pro", "sym", "dep"]


# ===================== 核心工具函数 =====================
def clean_medical_text(text):
    """清洗医疗文本：去除特殊字符、冗余空格，保留原始语义"""
    text = re.sub(r'[★■●▲◆\t\r\u3000]', '', text)  # 去除特殊符号
    text = re.sub(r'\s+', ' ', text).strip()  # 合并多余空格
    text = re.sub(r'([^a-zA-Z0-9\u4e00-\u9fa5])\1{2,}', r'\1', text)  # 去除无意义重复字符
    text = re.sub(r'^[()（）、，。：；]+|[()（）、，。：；]+$', '', text)  # 去除首尾无意义符号
    return text


def adjust_entity_indices(text, entities, old_text_len, offset=0):
    """调整实体的start_idx/end_idx（文本长度变化后同步更新）"""
    adjusted_entities = []
    new_text_len = len(text)

    for entity in entities:
        start = entity["start_idx"] + offset
        end = entity["end_idx"] + offset

        # 边界校验：确保实体下标在新文本范围内
        if start < 0:
            start = 0
        if end >= new_text_len:
            end = new_text_len - 1
        if start > end:
            continue

        # 更新实体文本（基于新文本截取）
        entity_text = text[start:end + 1]

        adjusted_entities.append({
            "start_idx": start,
            "end_idx": end,
            "type": entity["type"],
            "entity": entity_text
        })

    return adjusted_entities


def augment_minority_sample(item):
    """
    有意义增强小样本（【核心调整4】每次替换2-3个小类别实体，提升增强幅度）
    """
    text = item["text"]
    entities = [e.copy() for e in item["entities"]]  # 深拷贝避免修改原数据
    old_text_len = len(text)

    # 1. 小类别实体同义词替换（核心增强）
    augmented_text = text
    # 筛选样本中的小类别实体
    minor_ents = [e for e in entities if e["type"] in MINOR_CLASSES]
    if minor_ents:
        # 【核心调整】每次替换2-3个小类别实体（原1-2个）
        target_ents = random.sample(minor_ents, k=min(3, len(minor_ents)))
        for target_ent in target_ents:
            ent_text = target_ent["entity"]
            ent_type = target_ent["type"]

            # 找到该实体的同义词
            syn_candidates = []
            for word, syns in MEDICAL_SYNONYM.items():
                if word in ent_text and ent_type in MINOR_CLASSES:
                    syn_candidates.extend(syns)

            if not syn_candidates:
                continue

            # 随机选一个同义词替换
            syn = random.choice(syn_candidates)
            # 替换实体文本中的关键词
            new_ent_text = ent_text
            for word in MEDICAL_SYNONYM:
                if word in new_ent_text:
                    new_ent_text = new_ent_text.replace(word, syn)
                    break

            # 替换原文中的实体文本
            word_start = augmented_text.find(ent_text)
            if word_start == -1:
                continue
            word_end = word_start + len(ent_text)
            augmented_text = augmented_text[:word_start] + new_ent_text + augmented_text[word_end:]

            # 更新实体信息
            len_diff = len(new_ent_text) - len(ent_text)
            target_ent["entity"] = new_ent_text
            target_ent["end_idx"] += len_diff

            # 调整后续实体的下标
            for ent in entities:
                if ent["start_idx"] > word_end:
                    ent["start_idx"] += len_diff
                    ent["end_idx"] += len_diff

    # 2. 句式微调（20%概率，降低过拟合风险）
    prefix = ""
    suffix = ""
    if random.random() < 0.2:
        # 可选前缀（医疗文本常见）
        prefixes = ["患者", "该患者", "研究表明，", "临床发现，", "入院后，"]
        prefix = random.choice(prefixes)
        augmented_text = prefix + augmented_text

        # 可选后缀
        suffixes = ["，无明显缓解", "，建议进一步检查", "，需密切观察", "，予对症处理"]
        suffix = random.choice(suffixes)
        augmented_text += suffix

    # 3. 调整实体下标（前缀/后缀导致的偏移）
    if prefix or suffix:
        prefix_len = len(prefix)
        entities = adjust_entity_indices(augmented_text, entities, old_text_len, prefix_len)

    # 4. 清洗增强后的文本
    augmented_text = clean_medical_text(augmented_text)

    # 最终返回与原始格式完全一致的样本
    return {
        "text": augmented_text,
        "entities": entities
    }


def load_cmee_json(file_path):
    """加载原始JSON格式CMeeE数据，基础清洗"""
    with open(file_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)

    # 基础校验+文本清洗
    cleaned_data = []
    for item in raw_data:
        if "text" not in item or "entities" not in item:
            continue

        # 清洗文本
        clean_text = clean_medical_text(item["text"])
        if not clean_text:
            continue

        # 清洗实体（移除无效实体）
        clean_entities = []
        for ent in item["entities"]:
            # 校验实体字段完整性
            if not all(k in ent for k in ["start_idx", "end_idx", "type", "entity"]):
                continue
            # 校验下标合法性
            start = ent["start_idx"]
            end = ent["end_idx"]
            if start < 0 or end >= len(clean_text) or start > end:
                continue
            clean_entities.append(ent)

        cleaned_data.append({
            "text": clean_text,
            "entities": clean_entities
        })

    return cleaned_data


def balance_cmee_data(train_data):
    """样本均衡：按优化后的目标占比精准扩充小类别"""
    # 1. 统计原始类别分布（按实体数，而非样本数）
    cls_ent_count = Counter()  # 每个类别下的实体总数
    cls_sample_count = defaultdict(int)  # 每个类别下的样本数
    class_samples = defaultdict(list)  # 按类别存储样本

    for item in train_data:
        sample_ent_types = set()
        for ent in item["entities"]:
            ent_type = ent["type"]
            cls_ent_count[ent_type] += 1
            sample_ent_types.add(ent_type)
        # 统计样本数（一个样本含多个类别，会被计入多个类别）
        for ent_type in sample_ent_types:
            cls_sample_count[ent_type] += 1
            class_samples[ent_type].append(item)

    # 2. 计算总实体数（用于计算占比）
    total_ent_count = sum(cls_ent_count.values())
    print("原始类别分布（实体数）：")
    for cls, cnt in cls_ent_count.most_common():
        print(f"  {cls}: {cnt} ({cnt / total_ent_count:.2%})")

    # 3. 扩充小类别样本（按优化后的目标占比）
    augmented_samples = []
    for cls in MINOR_CLASSES:
        current_samples = class_samples[cls]
        current_sample_num = cls_sample_count[cls]
        current_ent_num = cls_ent_count[cls]

        if current_sample_num == 0:
            continue

        # 计算目标实体数
        target_ent_num = int(total_ent_count * MINORITY_TARGET_RATIO[cls])
        # 计算需要新增的实体数
        need_ent_num = target_ent_num - current_ent_num

        if need_ent_num <= 0:
            augmented_samples.extend(current_samples)
            continue

        # 计算需要扩充的样本数（按每个样本平均含该类别实体数）
        avg_ent_per_sample = current_ent_num / current_sample_num
        need_sample_num = int(need_ent_num / avg_ent_per_sample)

        # 限制最大扩充倍数（优化后更高）
        max_sample_num = current_sample_num * MAX_AUG_MULTIPLE[cls]
        need_sample_num = min(need_sample_num, max_sample_num)

        # 有意义增强小样本
        temp_aug = []
        while len(temp_aug) < need_sample_num:
            for item in current_samples:
                if len(temp_aug) >= need_sample_num:
                    break
                aug_item = augment_minority_sample(item)
                temp_aug.append(aug_item)

        augmented_samples.extend(temp_aug)
        print(f"扩充{cls}：原始{current_sample_num}条 → 新增{len(temp_aug)}条")

    # 4. 合并大类别样本（去重）
    majority_classes = [cls for cls in ENTITY_TYPES if cls not in MINOR_CLASSES]
    majority_samples = []
    seen_major_texts = set()
    for cls in majority_classes:
        for item in class_samples[cls]:
            if item["text"] not in seen_major_texts:
                seen_major_texts.add(item["text"])
                majority_samples.append(item)

    # 5. 合并小类别扩充样本（去重）
    seen_minor_texts = set()
    final_minor_samples = []
    for item in augmented_samples:
        if item["text"] not in seen_minor_texts:
            seen_minor_texts.add(item["text"])
            final_minor_samples.append(item)

    # 6. 合并所有样本并打乱
    final_data = majority_samples + final_minor_samples
    random.shuffle(final_data)

    return final_data


def process_cmee_data(raw_path, output_path, is_train=True):
    """完整处理流程：加载→清洗→扩充→保存原始JSON格式"""
    print(f"=== 处理 {raw_path} ===")
    # 1. 加载原始数据
    raw_data = load_cmee_json(raw_path)
    print(f"原始样本数：{len(raw_data)}")

    # 2. 训练集执行样本扩充均衡
    processed_data = raw_data
    if is_train:
        processed_data = balance_cmee_data(raw_data)
        print(f"扩充后样本数：{len(processed_data)}")

        # 统计扩充后类别分布（验证效果）
        cls_count = Counter()
        for item in processed_data:
            for ent in item["entities"]:
                cls_count[ent["type"]] += 1
        print("扩充后类别分布：")
        total = sum(cls_count.values())
        for cls, cnt in cls_count.most_common():
            print(f"  {cls}: {cnt} ({cnt / total:.2%})")

    # 3. 保存为原始JSON格式（数组型，与输入完全一致）
    with open(output_path, "w", encoding="utf-8") as f:
        # 格式化输出，保持与原始一致的缩进
        json.dump(processed_data, f, ensure_ascii=False, indent=2)

    print(f"处理完成，保存至：{output_path}")
    print(f"最终样本数：{len(processed_data)}\n")


# ===================== 执行处理 =====================
if __name__ == "__main__":
    random.seed(42)  # 固定随机种子，保证结果可复现

    # 处理训练集（含扩充均衡）
    process_cmee_data(RAW_TRAIN_PATH, OUTPUT_TRAIN_PATH, is_train=True)

    # 处理验证集（仅清洗，不扩充）
    process_cmee_data(RAW_DEV_PATH, OUTPUT_DEV_PATH, is_train=False)