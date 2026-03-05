import os
import torch
import json

from transformers import BertTokenizer


class CommonConfig:
    bert_dir = "./chinese-bert-wwm-ext"
    output_dir = "./checkpoint/"
    data_dir = "./data/"


class NerConfig:
    def __init__(self, data_name):
        cf = CommonConfig()
        self.bert_dir = cf.bert_dir  # 保持不变（中文bert-wwm-ext）
        self.output_dir = cf.output_dir
        self.output_dir = os.path.join(self.output_dir, data_name)
        if not os.path.exists(self.output_dir):
            os.mkdir(self.output_dir)
        self.data_dir = cf.data_dir

        # 核心：指向CMeEE的ner_data目录
        self.data_path = os.path.join(os.path.join(self.data_dir, data_name), "ner_data")

        # 读取CMeEE标签（自动适配，无需手动改）
        with open(os.path.join(self.data_path, "labels.txt"), "r", encoding="utf-8") as fp:
            self.labels = fp.read().strip().split("\n")
        self.bio_labels = ["O"]
        for label in self.labels:
            self.bio_labels.append("B-{}".format(label))
            self.bio_labels.append("I-{}".format(label))
        self.num_labels = len(self.bio_labels)
        self.label2id = {label: i for i, label in enumerate(self.bio_labels)}
        self.id2label = {i: label for i, label in enumerate(self.bio_labels)}

        # 关键参数（根据GPU显存调整）
        self.max_seq_len = 512  # 医疗文本通常较短，256足够
        self.epochs = 5  # 医疗数据建议训练5-10轮
        self.train_batch_size = 8  # 12G显存建议8，8G显存建议4
        self.dev_batch_size = 8
        self.bert_learning_rate = 3e-5  # BERT层学习率（固定）
        self.crf_learning_rate = 3e-3  # CRF/LSTM层学习率（固定）
        self.adam_epsilon = 1e-8
        self.weight_decay = 0.01
        self.warmup_proportion = 0.01
        self.save_step = 500  # 每500步保存一次模型
