import os
import json
import torch
import numpy as np
import random
from collections import namedtuple
from model import BertNer
from seqeval.metrics.sequence_labeling import get_entities
from seqeval.metrics import classification_report
from transformers import BertTokenizer


def get_args(args_path, args_name=None):
    with open(args_path, "r", encoding="utf-8") as fp:
        args_dict = json.load(fp)
    args = namedtuple(args_name, args_dict.keys())(*args_dict.values())
    return args


class Predictor:
    # 保留原有Predictor类代码（无需修改）
    def __init__(self, data_name):
        self.data_name = data_name
        self.ner_args = get_args(os.path.join("./checkpoint/{}/".format(data_name), "ner_args.json"), "ner_args")
        self.ner_id2label = {int(k): v for k, v in self.ner_args.id2label.items()}
        self.tokenizer = BertTokenizer.from_pretrained(self.ner_args.bert_dir)
        self.max_seq_len = self.ner_args.max_seq_len
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.ner_model = BertNer(self.ner_args)
        self.ner_model.load_state_dict(
            torch.load(os.path.join(self.ner_args.output_dir, "pytorch_model_ner.bin"), map_location="cpu"))
        self.ner_model.to(self.device)
        self.data_name = data_name

    def ner_tokenizer(self, text):
        text = text[:self.max_seq_len - 2]
        text = ["[CLS]"] + [i for i in text] + ["[SEP]"]
        tmp_input_ids = self.tokenizer.convert_tokens_to_ids(text)
        input_ids = tmp_input_ids + [0] * (self.max_seq_len - len(tmp_input_ids))
        attention_mask = [1] * len(tmp_input_ids) + [0] * (self.max_seq_len - len(tmp_input_ids))
        input_ids = torch.tensor(np.array([input_ids]))
        attention_mask = torch.tensor(np.array([attention_mask]))
        return input_ids, attention_mask

    def ner_predict(self, text):
        input_ids, attention_mask = self.ner_tokenizer(text)
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        output = self.ner_model(input_ids, attention_mask)
        attention_mask = attention_mask.detach().cpu().numpy()
        length = sum(attention_mask[0])
        logits = output.logits
        logits = logits[0][1:length - 1]
        logits = [self.ner_id2label[i] for i in logits]
        entities = get_entities(logits)
        result = {}
        for ent in entities:
            ent_name = ent[0]
            ent_start = ent[1]
            ent_end = ent[2]
            if ent_name not in result:
                result[ent_name] = [("".join(text[ent_start:ent_end + 1]), ent_start, ent_end)]
            else:
                result[ent_name].append(("".join(text[ent_start:ent_end + 1]), ent_start, ent_end))
        # 新增：返回原始logits（用于计算seqeval指标）
        return result, logits


# 新增：验证集采样并验证的函数
def eval_dev_sample(data_name, sample_ratio=0.3, random_seed=42):
    """
    采样验证集部分数据，用predict.py的Predictor做验证
    :param data_name: 数据集名称（如dgre/duie）
    :param sample_ratio: 采样比例（0~1）
    :param random_seed: 随机种子（保证复现）
    """
    # 1. 加载完整验证集
    dev_path = f"./data/{data_name}/ner_data/dev.txt"
    with open(dev_path, "r", encoding="utf-8") as fp:
        dev_data = [json.loads(line.strip()) for line in fp.readlines() if line.strip()]

    # 2. 采样部分数据
    random.seed(random_seed)
    sample_num = int(len(dev_data) * sample_ratio)
    dev_sample = random.sample(dev_data, sample_num)
    print(f"验证集总数：{len(dev_data)}，采样数量：{len(dev_sample)}")

    # 3. 初始化预测器
    predictor = Predictor(data_name)

    # 4. 遍历采样数据，预测并收集结果
    preds = []  # 预测标签序列
    trues = []  # 真实标签序列
    for sample in dev_sample:
        text = "".join(sample["text"])  # 拼接字符为完整文本
        true_labels = sample["labels"]  # 真实BIO标签

        # 调用预测函数（复用原有ner_predict）
        _, pred_logits = predictor.ner_predict(text)

        # 对齐长度（避免文本截断导致的长度不一致）
        min_len = min(len(true_labels), len(pred_logits))
        true_labels = true_labels[:min_len]
        pred_logits = pred_logits[:min_len]

        preds.append(pred_logits)
        trues.append(true_labels)

    # 5. 输出评估报告
    report = classification_report(trues, preds, digits=4)
    print("=" * 50 + " 采样验证结果 " + "=" * 50)
    print(report)


if __name__ == "__main__":

    eval_dev_sample(
        data_name="cmee",  # 数据集名称
        sample_ratio=0.1,  # 仅用10%的验证集数据
    )