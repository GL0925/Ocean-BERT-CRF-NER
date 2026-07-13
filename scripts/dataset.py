"""
数据处理模块
- 解析JSONL
- 生成BIO标签
- 构建Dataset
"""
import json
import random
from pathlib import Path
from typing import List, Tuple, Dict

import torch
from torch.utils.data import Dataset

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import (
    ENTITY_TYPES, TAG_NAMES,
    RAW_DATA_FILE, DATA_DIR, RANDOM_SEED,
    TRAIN_RATIO, TEST_RATIO
)


def convert_to_bio(text: str, label_dict: dict) -> List[Tuple[str, str]]:
    """
    将原始数据转换为BIO格式

    Args:
        text: 原始文本
        label_dict: {"LOC": {"北极": [[0, 1]]}, "PHE": {"海冰": [[2, 3]]}}

    Returns:
        [(char, tag), ...] 如 [('北', 'B-LOC'), ('极', 'I-LOC'), ...]
    """
    n = len(text)
    tags = ["O"] * n

    # 收集所有实体及其位置
    entities = []
    for entity_type, entities_dict in label_dict.items():
        for entity_text, positions in entities_dict.items():
            for start, end in positions:
                entities.append((start, end, entity_type))

    # 按起始位置排序，相同起始位置按长度降序（优先匹配长实体）
    entities.sort(key=lambda x: (x[0], -(x[1] - x[0])))

    # 标注BIO标签
    for start, end, entity_type in entities:
        # 检查是否已被标注（避免重叠）
        if all(tags[i] == "O" for i in range(start, end + 1)):
            tags[start] = f"B-{entity_type}"
            for i in range(start + 1, end + 1):
                tags[i] = f"I-{entity_type}"

    return [(text[i], tags[i]) for i in range(n)]


def load_and_process_data(data_file: str = None) -> List[List[Tuple[str, str]]]:
    """
    读取JSONL文件并转换为BIO格式

    Returns:
        [[(char, tag), ...], ...]
    """
    if data_file is None:
        data_file = RAW_DATA_FILE

    all_data = []
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            text = item["text"]
            label_dict = item["label"]
            bio_data = convert_to_bio(text, label_dict)
            all_data.append(bio_data)

    return all_data


def split_data(data: List, train_ratio: float = TRAIN_RATIO, test_ratio: float = TEST_RATIO):
    """分割数据集"""
    random.seed(RANDOM_SEED)
    random.shuffle(data)

    n = len(data)
    train_end = int(n * train_ratio)

    train_data = data[:train_end]
    test_data = data[train_end:]

    return train_data, test_data


def save_to_txt(data: List[List[Tuple[str, str]]], filepath: str):
    """保存为txt格式（每行一个字符+标签，空行分隔句子）"""
    with open(filepath, "w", encoding="utf-8") as f:
        for sentence in data:
            for char, tag in sentence:
                f.write(f"{char}\t{tag}\n")
            f.write("\n")  # 句子间空行


class NERDataset(Dataset):
    """NER数据集，适配CharTokenizer"""

    def __init__(self, data: List[List[Tuple[str, str]]], tokenizer, max_len: int = 256):
        self.data = data
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        sentence = self.data[idx]
        text = "".join([item[0] for item in sentence])
        tags = [item[1] for item in sentence]

        # 编码
        token_ids, attention_mask = self.tokenizer.encode(text, self.max_len)

        # 标签对齐：字符级tokenizer，1字=1token（跳过CLS和SEP）
        aligned_tags = [-100]  # CLS
        for i, tag in enumerate(tags):
            if i + 1 < self.max_len - 1:  # 不超过max_len-1（留SEP）
                aligned_tags.append(TAG_NAMES.index(tag))
        # SEP和PAD位置
        while len(aligned_tags) < self.max_len:
            aligned_tags.append(-100)

        return {
            "input_ids": torch.tensor(token_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(aligned_tags, dtype=torch.long)
        }


def prepare_data():
    """准备数据：读取、分割、保存"""
    print("加载数据...")
    all_data = load_and_process_data()
    print(f"总样本数: {len(all_data)}")

    train_data, test_data = split_data(all_data)
    print(f"训练集: {len(train_data)}, 测试集: {len(test_data)}")

    # 保存
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    save_to_txt(train_data, DATA_DIR / "train.txt")
    save_to_txt(test_data, DATA_DIR / "test.txt")
    print(f"数据已保存到 {DATA_DIR}")

    return train_data, test_data


if __name__ == "__main__":
    prepare_data()
