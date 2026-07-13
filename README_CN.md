# OceanNER

[English](README.md)

基于 BERT 的海洋领域命名实体识别（NER）系统，支持 MLM 预训练 + CRF 序列标注两阶段训练。

## 模型架构

- **编码器**: 3层 Transformer（d_model=768, 12头注意力）
- **序列标注**: CRF 解码器
- **参数量**: 5450万
- **词表大小**: 21,128（中文字符级）

## 模型指标

| 指标 | 数值 |
|------|------|
| 精确率 | 98.59% |
| 召回率 | 98.55% |
| F1 分数 | **98.56%** |

**实体类型**: 地名(LOC)、物理现象(PHE)、物种(SPE)、设备仪器(EQU)、方法指标(MET)、时间(TIME)、化学物质(CHEM)（共7类）

## 训练流程

### 阶段1: MLM 预训练
- 多比例 mask 增强（10%/15%/20%）
- 余弦退火学习率调度
- 早停机制（patience=15）

### 阶段2: NER 微调
- CRF 序列标注
- 类别加权损失函数（处理实体不平衡）
- 早停机制（patience=15）

## 快速开始

### 环境安装

```bash
pip install torch tqdm scikit-learn matplotlib
```

### 训练

```bash
# 完整流程（MLM + NER）
python train.py

# 跳过 MLM，使用随机初始化
# 在 config.py 中设置 LOAD_MLM_WEIGHTS = False
```

### 推理

训练完成后，运行推理：

```bash
python inference.py
```

**推理示例：**

```
输入：台风通过风应力直接激发表层近惯性运动，而中尺度涡旋通过改变局地涡度场调控能量的垂向传播，暖涡充当能量下传的"导管"，冷涡则形成传播屏障
识别结果：
  物理现象：['台风', '中尺度涡', '暖涡', '冷涡']
```

## 项目结构

```
oceanNER/
├── config.py          # 配置文件
├── train.py           # 训练脚本
├── inference.py       # 推理脚本
├── model/
│   └── bert.py        # BERT + CRF 模型
├── scripts/
│   ├── tokenizer.py   # 字符级分词器
│   └── dataset.py     # 数据处理
├── data/
│   └── ocean_ner_data.jsonl
├── bert-base-chinese/
│   └── vocab.txt      # 词表文件
└── output/
    ├── weights/       # 模型权重
    ├── log/           # 训练日志
    └── curve/         # 训练曲线
```

## 配置说明

主要参数在 `config.py` 中：

```python
MODEL_NAME = "bert"
USE_CRF = True
LOAD_MLM_WEIGHTS = True
BATCH_SIZE = 64
EPOCHS = 100
LEARNING_RATE = 1e-4
MAX_SEQ_LEN = 256
```

## 数据格式

输入 JSONL 格式：

```json
{"text": "北极海冰覆盖面积持续减少", "label": {"LOC": {"北极": [[0, 1]]}, "PHE": {"海冰": [[3, 4]]}}}
```

