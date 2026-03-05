import os
import json
import torch
import numpy as np

from config import NerConfig
from model import BertNer
from data_loader import NerDataset

from tqdm import tqdm
from seqeval.metrics import classification_report
from torch.utils.data import DataLoader
from transformers import AdamW, get_linear_schedule_with_warmup, BertTokenizer


class Trainer:
    def __init__(self,
                 output_dir=None,
                 model=None,
                 train_loader=None,
                 save_step=500,
                 dev_loader=None,
                 test_loader=None,
                 optimizer=None,
                 schedule=None,
                 epochs=1,
                 device="cpu",
                 id2label=None,
                 resume_step=0):  # 新增：恢复训练的起始步数
        self.output_dir = output_dir
        self.model = model
        self.train_loader = train_loader
        self.dev_loader = dev_loader
        self.test_loader = test_loader
        self.epochs = epochs
        self.device = device
        self.optimizer = optimizer
        self.schedule = schedule
        self.id2label = id2label
        self.save_step = save_step
        self.total_step = len(self.train_loader) * self.epochs
        self.resume_step = resume_step  # 保存恢复步数

    def train(self):
        # 修改：从恢复步数开始计数
        global_step = self.resume_step + 1
        for epoch in range(1, self.epochs + 1):
            for step, batch_data in enumerate(self.train_loader):
                self.model.train()
                for key, value in batch_data.items():
                    batch_data[key] = value.to(self.device)
                input_ids = batch_data["input_ids"]
                attention_mask = batch_data["attention_mask"]
                labels = batch_data["labels"]
                output = self.model(input_ids, attention_mask, labels)
                loss = output.loss
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                self.schedule.step()
                print(
                    f"【train】{epoch}/{self.epochs} {global_step}/{self.total_step + self.resume_step} loss:{loss.item()}")
                global_step += 1
                if global_step % self.save_step == 0:
                    # 保存时同时保存优化器和调度器状态
                    save_dict = {
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state_dict': self.optimizer.state_dict(),
                        'scheduler_state_dict': self.schedule.state_dict(),
                        'global_step': global_step - 1  # 保存当前已完成的步数
                    }
                    torch.save(save_dict, os.path.join(self.output_dir, "pytorch_model_ner_old.bin"))

        # 最终保存也包含完整状态
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.schedule.state_dict(),
            'global_step': global_step - 1
        }
        torch.save(save_dict, os.path.join(self.output_dir, "pytorch_model_ner_old.bin"))

    def test(self):
        # 兼容新的保存格式
        checkpoint = torch.load(os.path.join(self.output_dir, "pytorch_model_ner_old.bin"), map_location=self.device)
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        self.model.eval()
        preds = []
        trues = []

        # 使用torch.no_grad()避免测试时占用显存
        with torch.no_grad():
            for step, batch_data in enumerate(tqdm(self.test_loader)):
                for key, value in batch_data.items():
                    batch_data[key] = value.to(self.device)
                input_ids = batch_data["input_ids"]
                attention_mask = batch_data["attention_mask"]
                labels = batch_data["labels"]

                # 前向传播（测试时不需要传入labels）
                output = self.model(input_ids, attention_mask)
                logits = output.logits

                # 转到CPU并转换为numpy
                attention_mask_np = attention_mask.detach().cpu().numpy()
                labels_np = labels.detach().cpu().numpy()
                logits_np = logits.detach().cpu().numpy()

                batch_size = input_ids.size(0)
                for i in range(batch_size):
                    # 获取有效长度（去掉padding部分）
                    length = sum(attention_mask_np[i])
                    # 截取有效部分（去掉CLS token，即[1:length]）
                    logit_slice = logits_np[i][1:length]  # 形状：(有效长度-1, 标签数)
                    label_slice = labels_np[i][1:length]  # 形状：(有效长度-1,)

                    # 1. 对预测logit取argmax得到标签ID
                    pred_label_ids = np.argmax(logit_slice, axis=-1)  # 形状：(有效长度-1,)
                    # 2. 转换为标签名称
                    pred_label = [self.id2label[id] for id in pred_label_ids]
                    true_label = [self.id2label[id] for id in label_slice]

                    preds.append(pred_label)
                    trues.append(true_label)

        # 生成分类报告
        report = classification_report(trues, preds)
        return report


def build_optimizer_and_scheduler(args, model, t_total):
    module = (
        model.module if hasattr(model, "module") else model
    )

    # 差分学习率
    no_decay = ["bias", "LayerNorm.weight"]
    model_param = list(module.named_parameters())

    bert_param_optimizer = []
    other_param_optimizer = []

    for name, para in model_param:
        space = name.split('.')
        if space[0] == 'bert_module' or space[0] == "bert":
            bert_param_optimizer.append((name, para))
        else:
            other_param_optimizer.append((name, para))

    optimizer_grouped_parameters = [
        # bert other module
        {"params": [p for n, p in bert_param_optimizer if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay, 'lr': args.bert_learning_rate},
        {"params": [p for n, p in bert_param_optimizer if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0, 'lr': args.bert_learning_rate},

        # 其他模块，差分学习率
        {"params": [p for n, p in other_param_optimizer if not any(nd in n for nd in no_decay)],
         "weight_decay": args.weight_decay, 'lr': args.crf_learning_rate},
        {"params": [p for n, p in other_param_optimizer if any(nd in n for nd in no_decay)],
         "weight_decay": 0.0, 'lr': args.crf_learning_rate},
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=args.bert_learning_rate, eps=args.adam_epsilon)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(args.warmup_proportion * t_total), num_training_steps=t_total
    )

    return optimizer, scheduler


def main(data_name, resume_training=False, resume_path=None):
    """
    主函数
    :param data_name: 数据集名称
    :param resume_training: 是否恢复训练
    :param resume_path: 恢复训练的模型路径
    """
    args = NerConfig(data_name)

    # 创建输出目录（如果不存在）
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(args.output_dir, "ner_args.json"), "w") as fp:
        json.dump(vars(args), fp, ensure_ascii=False, indent=2)

    tokenizer = BertTokenizer.from_pretrained(args.bert_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载数据并过滤空行
    with open(os.path.join(args.data_path, "train_processed.txt"), "r", encoding="utf-8") as fp:
        train_data = fp.read().split("\n")
    train_data = [json.loads(d) for d in train_data if d.strip()]

    with open(os.path.join(args.data_path, "dev_prosessed.txt"), "r", encoding="utf-8") as fp:
        dev_data = fp.read().split("\n")
    dev_data = [json.loads(d) for d in dev_data if d.strip()]

    # 创建数据集和数据加载器
    train_dataset = NerDataset(train_data, args, tokenizer)
    dev_dataset = NerDataset(dev_data, args, tokenizer)
    train_loader = DataLoader(train_dataset, shuffle=True, batch_size=args.train_batch_size,
                              num_workers=0)  # Windows下num_workers设为0避免报错
    dev_loader = DataLoader(dev_dataset, shuffle=False, batch_size=args.dev_batch_size, num_workers=0)

    # 初始化模型
    model = BertNer(args)
    model.to(device)

    # 初始化恢复步数
    resume_step = 0

    # 构建优化器和调度器
    t_total = len(train_loader) * args.epochs
    optimizer, schedule = build_optimizer_and_scheduler(args, model, t_total)

    # 恢复训练逻辑
    if resume_training and resume_path and os.path.exists(resume_path):
        print(f"加载预训练模型：{resume_path}")
        checkpoint = torch.load(resume_path, map_location=device)

        # 加载模型权重
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
            # 加载优化器状态
            if 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            # 加载调度器状态
            if 'scheduler_state_dict' in checkpoint:
                schedule.load_state_dict(checkpoint['scheduler_state_dict'])
            # 加载步数
            if 'global_step' in checkpoint:
                resume_step = checkpoint['global_step']
        else:
            # 兼容旧的权重格式
            model.load_state_dict(checkpoint)
        print(f"成功恢复训练，起始步数：{resume_step}")

    # 初始化Trainer
    trainer = Trainer(
        output_dir=args.output_dir,
        model=model,
        train_loader=train_loader,
        dev_loader=dev_loader,
        test_loader=dev_loader,
        optimizer=optimizer,
        schedule=schedule,
        epochs=args.epochs,
        device=device,
        id2label=args.id2label,
        resume_step=resume_step
    )

    # 开始训练
    trainer.train()

    # 测试并打印报告
    report = trainer.test()
    print("\n===== 测试报告 =====")
    print(report)


if __name__ == "__main__":
    data_name = "cmee"
    # 修改这里来启用恢复训练
    resume_training = True  # 设置为True表示恢复训练
    resume_path = "checkpoint/cmee/pytorch_model_ner.bin"  # 替换为你的模型路径

    main(data_name, resume_training=resume_training, resume_path=resume_path)