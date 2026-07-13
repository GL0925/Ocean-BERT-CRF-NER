#!/usr/bin/env python3
"""
OCEAN NER 推理脚本
"""
import sys
import json
import random
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import *
from scripts.tokenizer import CharTokenizer

# 中文标签映射
ENTITY_CN = {
    "LOC": "地名",
    "PHE": "物理现象",
    "SPE": "物种",
    "EQU": "设备仪器",
    "MET": "方法指标",
    "TIME": "时间",
    "CHEM": "化学物质",
}


def load_model(model_dir=None):
    """加载模型"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Tokenizer
    tokenizer = CharTokenizer(str(PROJECT_ROOT / "bert-base-chinese" / "vocab.txt"))

    # 构建模型
    model = build_model()

    # 加载权重 - 从weights目录查找当前模型的权重
    weight_dir = OUTPUT_DIR / "weights"
    model_path = None

    # 查找包含模型名的权重文件（优先找nomlm，因为当前配置可能是nomlm）
    for f in weight_dir.glob(f"{MODEL_NAME}_*.pth"):
        if "pretrained" not in f.name and "nomlm" in f.name:
            model_path = f
            break

    # 如果没找到nomlm，找mlm版本
    if model_path is None:
        for f in weight_dir.glob(f"{MODEL_NAME}_*.pth"):
            if "pretrained" not in f.name:
                model_path = f
                break

    if model_path is None:
        raise FileNotFoundError(f"未找到 {MODEL_NAME} 模型权重，请检查 {weight_dir}")

    print(f"  加载模型: {model_path}")
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    return model, tokenizer, device


def predict(text, model, tokenizer, device):
    """预测单条文本"""
    token_ids, attention_mask = tokenizer.encode(text, MAX_SEQ_LEN)

    input_ids = torch.tensor([token_ids], dtype=torch.long).to(device)
    attention_mask_tensor = torch.tensor([attention_mask], dtype=torch.long).to(device)

    with torch.no_grad():
        _, logits = model(input_ids, attention_mask_tensor, task="ner")
        preds = model.decode(logits, attention_mask_tensor)[0]

    # 提取实体（字符级tokenizer，token_ids[0]=CLS, token_ids[1..n]=字符, token_ids[n+1]=SEP）
    entities = {t: [] for t in ENTITY_TYPES}
    current_entity = None
    current_start = None

    # 只处理attention_mask为1的位置，跳过CLS(位置0)和SEP
    for i, pred_id in enumerate(preds):
        if attention_mask[i] == 0:
            break
        if i == 0:  # 跳过CLS
            continue

        tag = TAG_NAMES[pred_id]
        char_idx = i - 1  # token位置-1 = 字符位置

        if tag.startswith("B-"):
            if current_entity is not None and current_start is not None:
                entity_text = text[current_start:char_idx]
                if entity_text:
                    entities[current_entity].append(entity_text)
            current_entity = tag[2:]
            current_start = char_idx
        elif tag.startswith("I-") and current_entity == tag[2:]:
            continue
        else:
            if current_entity is not None and current_start is not None:
                entity_text = text[current_start:char_idx]
                if entity_text:
                    entities[current_entity].append(entity_text)
                current_entity = None

    # 保存最后一个实体
    if current_entity is not None and current_start is not None:
        entity_text = text[current_start:]
        if entity_text:
            entities[current_entity].append(entity_text)

    return entities


def demo(model, tokenizer, device, data_file=None, num_samples=5):
    """展示推理结果示例"""
    if data_file is None:
        data_file = RAW_DATA_FILE

    samples = []
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))

    random.seed(42)
    random.shuffle(samples)
    samples = samples[:num_samples]

    print("=" * 60)
    print(f"  推理示例（共{num_samples}条）")
    print("=" * 60)

    for i, sample in enumerate(samples, 1):
        text = sample["text"]
        entities = predict(text, model, tokenizer, device)

        print(f"\n【第{i}条】")
        print(f"输入：{text}")
        print("识别结果：")
        has_entity = False
        for entity_type, entity_list in entities.items():
            if entity_list:
                has_entity = True
                cn_name = ENTITY_CN.get(entity_type, entity_type)
                print(f"  {cn_name}：{entity_list}")
        if not has_entity:
            print("  未识别到实体")

    print("\n" + "=" * 60)


def main():
    """交互式推理"""
    print("=" * 60)
    print(f"  OCEAN NER 推理 | 模型: {MODEL_NAME}")
    print("=" * 60 + "\n")

    print("加载模型...")
    model, tokenizer, device = load_model()
    print("模型加载完成！\n")

    # 先展示5条示例
    demo(model, tokenizer, device)

    print("\n输入文本进行NER预测（输入 q 退出）：")
    while True:
        text = input("\n> ").strip()
        if text.lower() == 'q':
            break
        if not text:
            continue

        entities = predict(text, model, tokenizer, device)

        print("\n识别结果：")
        has_entity = False
        for entity_type, entity_list in entities.items():
            if entity_list:
                has_entity = True
                cn_name = ENTITY_CN.get(entity_type, entity_type)
                print(f"  {cn_name}：{entity_list}")

        if not has_entity:
            print("  未识别到实体")


if __name__ == "__main__":
    main()
