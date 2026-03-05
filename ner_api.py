# 导入所有必要依赖
import os
import sys
import json
import warnings
import torch
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
from transformers import BertTokenizer, BertConfig, BertModel
from seqeval.metrics.sequence_labeling import get_entities
import torch.nn as nn
from torchcrf import CRF  # 需安装：pip install pytorch-crf==0.7.2

# 关键：禁用联网，使用本地模型
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_DISABLE_DOWNLOAD_PROGRESS_BARS"] = "1"

# 忽略无关警告
warnings.filterwarnings("ignore")

# ====================== 1. 初始化FastAPI + 跨域配置 ======================
app = FastAPI(title="CMeeE医疗实体识别API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"]
)

# ====================== 2. 配置项 ======================
DATA_NAME = "cmee"  # 替换为你的数据集名称
CHECKPOINT_PATH = f"./checkpoint/{DATA_NAME}/"
BERT_DIR = "./chinese-bert-wwm-ext/"  # 本地模型路径
MAX_SEQ_LEN = 512
DEFAULT_LABEL = "O"  # 默认标签（未识别到实体）

# ====================== 3. 加载配置和Tokenizer ======================
# 加载ner_args配置
try:
    with open(os.path.join(CHECKPOINT_PATH, "ner_args.json"), "r", encoding="utf-8") as fp:
        ner_args = json.load(fp)
except FileNotFoundError:
    raise FileNotFoundError(f"未找到配置文件：{CHECKPOINT_PATH}/ner_args.json")

# 处理id2label（容错：确保键为int，值存在）
ner_id2label = {}
for k, v in ner_args.get("id2label", {}).items():
    try:
        ner_id2label[int(k)] = v
    except (ValueError, TypeError):
        continue
# 确保至少有默认标签
if not ner_id2label:
    ner_id2label = {0: DEFAULT_LABEL}
num_labels = len(ner_id2label)

# 加载tokenizer（容错）
try:
    tokenizer = BertTokenizer.from_pretrained(BERT_DIR)
except Exception as e:
    raise RuntimeError(f"加载Tokenizer失败：{str(e)}")

# 设备配置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备：{device}")


# ====================== 4. 模型类定义 ======================
class ModelOutput:
    def __init__(self, logits, labels=None, loss=None):
        self.logits = logits
        self.labels = labels
        self.loss = loss


class BertNer(nn.Module):
    def __init__(self, args):
        super(BertNer, self).__init__()
        # 加载BERT
        try:
            self.bert = BertModel.from_pretrained(args.bert_dir, ignore_mismatched_sizes=True)
        except Exception:
            self.bert = BertModel.from_pretrained("./model_hub/chinese-bert-wwm-ext/", ignore_mismatched_sizes=True)

        self.bert_config = BertConfig.from_pretrained(args.bert_dir)
        hidden_size = self.bert_config.hidden_size

        # LSTM配置
        self.lstm_hiden = 128
        self.max_seq_len = args.max_seq_len
        self.bilstm = nn.LSTM(
            hidden_size,
            self.lstm_hiden,
            num_layers=1,
            bidirectional=True,
            batch_first=True,
            dropout=0.0
        )

        self.linear = nn.Linear(self.lstm_hiden * 2, args.num_labels)
        self.crf = CRF(args.num_labels, batch_first=True)

    def forward(self, input_ids, attention_mask, labels=None):
        try:
            bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            seq_out = bert_output[0]
            batch_size = seq_out.size(0)

            seq_out, _ = self.bilstm(seq_out)
            seq_out = seq_out.contiguous().view(-1, self.lstm_hiden * 2)
            seq_out = seq_out.contiguous().view(batch_size, self.max_seq_len, -1)
            seq_out = self.linear(seq_out)

            logits = self.crf.decode(seq_out, mask=attention_mask.bool())
            loss = None
            if labels is not None:
                loss = -self.crf(seq_out, labels, mask=attention_mask.bool(), reduction='mean')

            return ModelOutput(logits, labels, loss)
        except Exception as e:
            raise RuntimeError(f"模型forward失败：{str(e)}")


# ====================== 5. 加载模型 ======================
class NerConfig:
    def __init__(self, ner_args):
        self.bert_dir = ner_args.get("bert_dir", BERT_DIR)
        self.max_seq_len = ner_args.get("max_seq_len", MAX_SEQ_LEN)
        self.num_labels = len(ner_id2label)


model_args = NerConfig(ner_args)
model = BertNer(model_args)

# 加载权重（容错）
try:
    model_path = os.path.join(CHECKPOINT_PATH, "pytorch_model_ner.bin")
    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
except FileNotFoundError:
    raise FileNotFoundError(f"未找到模型文件：{model_path}")
except Exception as e:
    raise RuntimeError(f"加载模型权重失败：{str(e)}")

model.to(device)
model.eval()
print("模型加载成功！")


# ====================== 6. 请求体定义 ======================
class TextRequest(BaseModel):
    text: str


class BatchTextRequest(BaseModel):
    texts: List[str]


# ====================== 7. 核心预测函数（最终修复版） ======================
def ner_predict(text: str) -> Dict[str, Any]:
    """
    单文本实体识别（完整容错，无运行时异常）
    """
    # 初始化结果
    result = {
        "text": text,
        "entities": [],
        "entity_stats": {}
    }

    # 空文本直接返回
    if not text.strip():
        return result

    try:
        # 文本预处理
        text_truncated = text[:MAX_SEQ_LEN - 2]  # 预留[CLS]/[SEP]
        text_list = list(text_truncated)
        tokens = ["[CLS]"] + text_list + ["[SEP]"]
        valid_len = len(tokens)

        # 转换为input_ids和attention_mask
        input_ids = tokenizer.convert_tokens_to_ids(tokens)
        attention_mask = [1] * valid_len

        # 填充到MAX_SEQ_LEN
        input_ids = input_ids + [0] * (MAX_SEQ_LEN - valid_len)
        attention_mask_padded = attention_mask + [0] * (MAX_SEQ_LEN - valid_len)

        # 转tensor
        input_ids_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
        attention_mask_tensor = torch.tensor([attention_mask_padded], dtype=torch.long).to(device)

        # 模型推理（禁用梯度）
        with torch.no_grad():
            output = model(input_ids_tensor, attention_mask_tensor)

        # 解析logits（容错）
        logits = output.logits[0] if output.logits and len(output.logits) > 0 else []
        # 只保留文本部分（去掉[CLS]/[SEP]）
        logits = logits[1:-1] if len(logits) >= 2 else []

        # 转换为标签（容错：处理无效id）
        labels = []
        for idx in logits:
            try:
                labels.append(ner_id2label.get(int(idx), DEFAULT_LABEL))
            except (ValueError, TypeError):
                labels.append(DEFAULT_LABEL)

        # 确保labels长度和文本一致
        if len(labels) < len(text_list):
            labels += [DEFAULT_LABEL] * (len(text_list) - len(labels))
        elif len(labels) > len(text_list):
            labels = labels[:len(text_list)]

        # 解析实体（容错）
        entities = get_entities(labels)
        for ent in entities:
            try:
                ent_type, start, end = ent
                # 防止索引越界
                if start < 0 or end >= len(text_list):
                    continue
                ent_text = "".join(text_list[start:end + 1])
                entity_item = {
                    "type": ent_type,
                    "text": ent_text,
                    "start": start,
                    "end": end,
                    "length": end - start + 1
                }
                result["entities"].append(entity_item)

                # 统计实体
                if ent_type not in result["entity_stats"]:
                    result["entity_stats"][ent_type] = 0
                result["entity_stats"][ent_type] += 1
            except Exception:
                continue

        return result

    except Exception as e:
        # 捕获所有异常，返回友好结果
        print(f"预测异常：{str(e)}")
        return result


# ====================== 8. 接口定义（最终版） ======================
@app.post("/ner", summary="简易NER接口")
async def ner_simple(request: TextRequest):
    try:
        result = ner_predict(request.text)
        # 适配前端的ner_result格式
        ner_result = [
            {
                "entity": item["text"],
                "type": item["type"],
                "start": item["start"],
                "end": item["end"]
            }
            for item in result["entities"]
        ]
        return {
            "code": 200,
            "msg": "success",
            "data": result,
            "ner_result": ner_result
        }
    except Exception as e:
        print(f"接口异常（/ner）：{str(e)}")
        return {
            "code": 500,
            "msg": f"识别失败：{str(e)}",
            "data": {"text": request.text, "entities": [], "entity_stats": {}},
            "ner_result": []
        }


@app.post("/api/ner/single", summary="标准单文本NER接口")
async def ner_single(request: TextRequest):
    try:
        result = ner_predict(request.text)
        return {
            "code": 200,
            "msg": "success",
            "data": result
        }
    except Exception as e:
        print(f"接口异常（/api/ner/single）：{str(e)}")
        # 500错误但返回友好格式，避免前端崩溃
        return {
            "code": 500,
            "msg": f"识别失败：{str(e)}",
            "data": {"text": request.text, "entities": [], "entity_stats": {}}
        }


@app.post("/api/ner/batch", summary="批量文本NER接口")
async def ner_batch(request: BatchTextRequest):
    try:
        results = [ner_predict(text) for text in request.texts]
        return {
            "code": 200,
            "msg": "success",
            "data": results
        }
    except Exception as e:
        print(f"接口异常（/api/ner/batch）：{str(e)}")
        return {
            "code": 500,
            "msg": f"批量识别失败：{str(e)}",
            "data": []
        }


@app.get("/api/health", summary="服务健康检查")
async def health_check():
    return {
        "code": 200,
        "msg": "service is running",
        "data": {
            "model": DATA_NAME,
            "device": str(device),
            "max_seq_len": MAX_SEQ_LEN,
            "model_loaded": True
        }
    }


# ====================== 9. 启动服务 ======================
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app="ner_api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        workers=1
    )