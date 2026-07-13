"""
OCEAN NER 配置文件
"""
import os
from pathlib import Path

# ============ GPU配置 ============
os.environ["CUDA_VISIBLE_DEVICES"] = "4"

# ============ 路径配置 ============
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
RAW_DATA_FILE = DATA_DIR / "ocean_ner_data.jsonl"

# ============ 模型名称 ============
MODEL_NAME = "bert"

# ============ 公共模型参数 ============
VOCAB_SIZE = 21128        # BERT词表大小
NUM_LABELS = 15           # O + 7类×2(B/I)
MAX_SEQ_LEN = 256
USE_CRF = True
# ============ 控制参数 ============
LOAD_MLM_WEIGHTS = True           # 阶段1 MLM预训练
# ============ 公共训练参数 ============
BATCH_SIZE = 64
GRADIENT_ACCUMULATION_STEPS = 1
EPOCHS = 100
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0

# ============ NER标签 ============
ENTITY_TYPES = ["LOC", "PHE", "SPE", "EQU", "MET", "TIME", "CHEM"]
TAG_NAMES = ["O"]
for t in ENTITY_TYPES:
    TAG_NAMES.append(f"B-{t}")
    TAG_NAMES.append(f"I-{t}")

# 手动类别权重
CLASS_WEIGHTS = [
    1.0,    # O
    3.0, 3.0,    # LOC
    3.0, 3.0,    # PHE
    4.0, 4.0,    # SPE
    8.0, 8.0,    # EQU
    3.0, 3.0,    # MET
    8.0, 8.0,    # TIME
    8.0, 8.0,    # CHEM
]

# ============ MLM预训练配置 ============
MLM_EPOCHS = 50
MLM_MASK_PROB = 0.15              # 验证集使用
MLM_MASK_PROBS = [0.10, 0.15, 0.20]  # 训练集多比例mask

# ============ 数据分割 ============
TRAIN_RATIO = 0.8
TEST_RATIO = 0.2
RANDOM_SEED = 42


# ============ 模型工厂函数 ============
def build_model(class_weights=None):
    from model.bert import BertNER
    return BertNER(
        vocab_size=VOCAB_SIZE,
        num_labels=NUM_LABELS,
        d_model=768,
        num_heads=12,
        num_layers=3,
        d_ff=3072,
        max_len=256,
        dropout=0.3,
        use_crf=USE_CRF,
        class_weights=class_weights,
    )
def get_exp_tag():
    """生成实验标签：模型名_crf/linear_mlm/nomlm"""
    crf = "crf" if USE_CRF else "linear"
    mlm = "mlm" if LOAD_MLM_WEIGHTS else "nomlm"
    return f"{MODEL_NAME}_{crf}_{mlm}"


def get_model_paths():
    """获取当前模型的保存路径"""
    tag = get_exp_tag()
    log_dir = OUTPUT_DIR / "log"
    weight_dir = OUTPUT_DIR / "weights"
    curve_dir = OUTPUT_DIR / "curve"
    return {
        "pretrained": weight_dir / f"{tag}_pretrained.pth",
        "best_model": weight_dir / f"{tag}.pth",
        "mlm_curve": curve_dir / f"{tag}_mlm.png",
        "ner_curve": curve_dir / f"{tag}_ner.png",
        "log": log_dir / f"{tag}.log",
        "log_dir": log_dir,
        "weight_dir": weight_dir,
        "curve_dir": curve_dir,
    }
