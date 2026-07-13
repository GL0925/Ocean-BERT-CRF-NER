#!/usr/bin/env python3
import os
import sys
import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parent))
from config import *
from scripts.dataset import NERDataset, load_and_process_data, split_data
from scripts.tokenizer import CharTokenizer

# 全局日志文件
_log_file = None


def LOG(msg):
    """打印到终端 + 写入文件"""
    print(msg)
    if _log_file:
        _log_file.write(msg + "\n")
        _log_file.flush()


# ============================================================
# 绘图
# ============================================================
def plot_mlm_curve(train_losses, val_losses, save_path):
    epochs = range(1, len(train_losses) + 1)
    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, 'b-o', label='Train Loss', markersize=4)
    plt.plot(epochs, val_losses, 'r-o', label='Val Loss', markersize=4)
    plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.title('Stage1 MLM Loss')
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()


def plot_ner_curves(train_losses, test_losses, precisions, recalls, f1s, save_path):
    epochs = range(1, len(train_losses) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(epochs, train_losses, 'b-o', label='Train Loss', markersize=4)
    ax1.plot(epochs, test_losses, 'r-o', label='Test Loss', markersize=4)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Loss'); ax1.set_title('Stage2 NER Loss')
    ax1.legend(); ax1.grid(True, alpha=0.3)
    ax2.plot(epochs, precisions, 'g-o', label='Precision', markersize=4)
    ax2.plot(epochs, recalls, 'm-o', label='Recall', markersize=4)
    ax2.plot(epochs, f1s, 'c-o', label='F1', markersize=4)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Score'); ax2.set_title('Stage2 NER Metrics')
    ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()


# ============================================================
# 阶段1: MLM
# ============================================================
class MLMDataset(Dataset):
    def __init__(self, texts, tokenizer, max_len=MAX_SEQ_LEN, mask_prob=MLM_MASK_PROB):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.mask_prob = mask_prob

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        token_ids, attention_mask = self.tokenizer.encode(text, self.max_len)
        input_ids = list(token_ids)
        labels = [-100] * len(input_ids)
        maskable = [i for i, (tid, am) in enumerate(zip(input_ids, attention_mask))
                    if am == 1 and tid not in self.tokenizer.special_ids]
        num_to_mask = max(1, int(len(maskable) * self.mask_prob))
        masked_positions = random.sample(maskable, min(num_to_mask, len(maskable)))
        for pos in masked_positions:
            labels[pos] = input_ids[pos]
            rand = random.random()
            if rand < 0.8:
                input_ids[pos] = self.tokenizer.mask_token_id
            elif rand < 0.9:
                input_ids[pos] = random.randint(0, self.tokenizer.vocab_size - 1)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)
        }


def load_texts(data_file=None):
    if data_file is None:
        data_file = RAW_DATA_FILE
    texts = []
    with open(data_file, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            texts.append(json.loads(line)["text"])
    return texts


def stage1_mlm(model, tokenizer, device):
    LOG("=" * 60)
    LOG("  Stage1: MLM 预训练")
    LOG("=" * 60)

    if not LOAD_MLM_WEIGHTS:
        LOG("  LOAD_MLM_WEIGHTS=False，跳过\n")
        return

    paths = get_model_paths()
    if paths["pretrained"].exists():
        LOG(f"  已存在: {paths['pretrained']}")
        LOG("  跳过\n")
        return

    texts = load_texts()
    LOG(f"  样本数: {len(texts)}")

    random.seed(RANDOM_SEED)
    random.shuffle(texts)
    split = int(len(texts) * 0.9)
    train_texts, val_texts = texts[:split], texts[split:]

    # 训练集：多比例mask合并
    from torch.utils.data import ConcatDataset
    train_datasets = [MLMDataset(train_texts, tokenizer, mask_prob=p) for p in MLM_MASK_PROBS]
    train_dataset = ConcatDataset(train_datasets)
    mask_str = "/".join([f"{int(p*100)}%" for p in MLM_MASK_PROBS])
    LOG(f"  训练集增强：{len(train_texts)} × {len(MLM_MASK_PROBS)} = {len(train_dataset)} 样本（mask {mask_str}）")

    # 验证集：保持原始15% mask
    val_dataset = MLMDataset(val_texts, tokenizer, mask_prob=MLM_MASK_PROB)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)

    model.to(device)
    LOG(f"  参数量: {sum(p.numel() for p in model.parameters()):,}")
    LOG(f"  训练: {len(train_dataset)}, 验证: {len(val_dataset)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MLM_EPOCHS, eta_min=1e-6)

    LOG("\n  开始MLM预训练...\n")
    train_losses, val_losses = [], []
    best_val_loss = float('inf')
    patience_counter, patience = 0, 15

    for epoch in range(MLM_EPOCHS):
        model.train()
        total_loss, num_batches = 0.0, 0
        for batch in tqdm(train_loader, desc=f"  MLM {epoch+1}/{MLM_EPOCHS}", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            loss, _ = model(input_ids, attention_mask, labels, task="mlm")
            if torch.isnan(loss):
                optimizer.zero_grad()
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()
            num_batches += 1

        scheduler.step()
        avg_train_loss = total_loss / max(num_batches, 1)
        train_losses.append(avg_train_loss)

        model.eval()
        val_loss, val_batches = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                loss, _ = model(input_ids, attention_mask, labels, task="mlm")
                val_loss += loss.item()
                val_batches += 1

        avg_val_loss = val_loss / max(val_batches, 1)
        val_losses.append(avg_val_loss)
        lr = scheduler.get_last_lr()[0]

        tag = ""
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            tag = " ✓ best"
            # 保存best权重
            paths["weight_dir"].mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), paths["pretrained"])
        else:
            patience_counter += 1

        LOG(f"  Epoch {epoch+1}/{MLM_EPOCHS} | LR: {lr:.2e} | Train: {avg_train_loss:.4f} | Val: {avg_val_loss:.4f}{tag}")

        plot_mlm_curve(train_losses, val_losses, paths["mlm_curve"])

        if patience_counter >= patience:
            LOG(f"\n  早停：连续{patience}轮val loss无下降，停止训练")
            break

    paths["weight_dir"].mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), paths["pretrained"])
    LOG(f"\n  ✓ MLM完成，保存: {paths['pretrained']}\n")


# ============================================================
# 阶段2: NER
# ============================================================
def stage2_ner(model, tokenizer, train_data, test_data, device):
    LOG("=" * 60)
    LOG("  Stage2: NER 微调")
    LOG("=" * 60)

    paths = get_model_paths()

    pretrained_path = paths["pretrained"]
    if LOAD_MLM_WEIGHTS and pretrained_path.exists():
        LOG(f"  加载MLM预训练权重: {pretrained_path}")
        state_dict = torch.load(pretrained_path, map_location=device, weights_only=True)
        # 过滤掉MLM头的权重，只加载编码器部分
        model_dict = model.state_dict()
        filtered = {k: v for k, v in state_dict.items() if k in model_dict}
        model_dict.update(filtered)
        model.load_state_dict(model_dict)
    else:
        LOG("  Transformer随机初始化")

    model.to(device)
    LOG(f"  参数量: {sum(p.numel() for p in model.parameters()):,}\n")

    train_dataset = NERDataset(train_data, tokenizer)
    test_dataset = NERDataset(test_data, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    LOG("  开始NER微调...\n")
    best_f1, patience_counter, patience = 0.0, 0, 15
    train_losses, test_losses, precisions, recalls, f1s = [], [], [], [], []

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"  NER {epoch+1}/{EPOCHS}", leave=False):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            loss, _ = model(input_ids, attention_mask, labels, task="ner")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()
            optimizer.zero_grad()
            total_loss += loss.item()

        scheduler.step()
        avg_train_loss = total_loss / len(train_loader)

        model.eval()
        all_preds, all_labels = [], []
        total_test_loss = 0.0
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                labels = batch["labels"].to(device)
                loss, logits = model(input_ids, attention_mask, labels, task="ner")
                total_test_loss += loss.item()
                preds = model.decode(logits, attention_mask)
                for pred_seq, label_seq, mask in zip(preds, labels, attention_mask):
                    seq_len = mask.sum().item()
                    pred_seq = pred_seq[:seq_len]
                    label_seq = label_seq[:seq_len].tolist()
                    filtered = [(p, l) for p, l in zip(pred_seq, label_seq) if l != -100]
                    if filtered:
                        all_preds.extend([p for p, l in filtered])
                        all_labels.extend([l for p, l in filtered])

        avg_test_loss = total_test_loss / len(test_loader)
        pred_names = [TAG_NAMES[p] for p in all_preds]
        label_names = [TAG_NAMES[l] for l in all_labels]
        report = classification_report(label_names, pred_names, output_dict=True, zero_division=0)
        precision = report['weighted avg']['precision']
        recall = report['weighted avg']['recall']
        f1 = report['weighted avg']['f1-score']
        lr = scheduler.get_last_lr()[0]

        train_losses.append(avg_train_loss)
        test_losses.append(avg_test_loss)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)

        tag = ""
        if f1 > best_f1:
            best_f1 = f1
            patience_counter = 0
            paths["weight_dir"].mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), paths["best_model"])
            tag = " ✓ best"
        else:
            patience_counter += 1

        LOG(f"  Epoch {epoch+1}/{EPOCHS} | LR: {lr:.2e} | P: {precision:.4f} | R: {recall:.4f} | F1: {f1:.4f}{tag}")

        plot_ner_curves(train_losses, test_losses, precisions, recalls, f1s, paths["ner_curve"])

        if patience_counter >= patience:
            LOG(f"\n  早停：连续{patience}轮无提升，停止训练")
            break

    LOG(f"\n  训练完成！最佳F1: {best_f1:.4f}")


# ============================================================
# 主函数
# ============================================================
def main():
    global _log_file
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    paths = get_model_paths()
    paths["log_dir"].mkdir(parents=True, exist_ok=True)
    paths["weight_dir"].mkdir(parents=True, exist_ok=True)
    paths["curve_dir"].mkdir(parents=True, exist_ok=True)
    _log_file = open(str(paths["log"]), "w", encoding="utf-8")

    LOG("=" * 60)
    LOG(f"  OCEAN NER | 模型: {MODEL_NAME}")
    LOG("=" * 60)
    LOG(f"  LOAD_MLM_WEIGHTS={LOAD_MLM_WEIGHTS}")
    LOG(f"  USE_CRF={USE_CRF}")
    LOG("=" * 60 + "\n")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    LOG(f"  设备: {device}\n")

    tokenizer = CharTokenizer(str(PROJECT_ROOT / "bert-base-chinese" / "vocab.txt"))
    LOG(f"  词表大小: {tokenizer.vocab_size}\n")

    class_weights = CLASS_WEIGHTS
    model = build_model(class_weights=class_weights)

    stage1_mlm(model, tokenizer, device)

    all_data = load_and_process_data()
    train_data, test_data = split_data(all_data)
    LOG(f"  训练集: {len(train_data)}, 测试集: {len(test_data)}\n")

    stage2_ner(model, tokenizer, train_data, test_data, device)

    _log_file.close()


if __name__ == "__main__":
    main()
