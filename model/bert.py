"""
BertNER - 完整NER模型
Transformer编码器 + MLM预训练头 + NER分类头
"""
import torch
import torch.nn as nn
import math


class MultiHeadSelfAttention(nn.Module):
    """多头自注意力"""

    def __init__(self, d_model, num_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        B, L, D = x.shape

        Q = self.W_q(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)

        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

        if attention_mask is not None:
            mask = attention_mask.unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn = self.dropout(torch.softmax(scores, dim=-1))
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(B, L, -1)
        return self.W_o(context)


class FeedForward(nn.Module):
    """前馈网络"""

    def __init__(self, d_model, d_ff, dropout=0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        self.gelu = nn.GELU()

    def forward(self, x):
        return self.linear2(self.dropout(self.gelu(self.linear1(x))))


class TransformerBlock(nn.Module):
    """Transformer Block"""

    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, attention_mask=None):
        x = self.norm1(x + self.dropout(self.attention(x, attention_mask)))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class BertEmbedding(nn.Module):
    """词嵌入 + 位置嵌入"""

    def __init__(self, vocab_size, d_model, max_len, dropout=0.1):
        super().__init__()
        self.word_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids):
        seq_len = input_ids.shape[1]
        positions = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        x = self.word_embedding(input_ids) + self.position_embedding(positions)
        return self.dropout(self.norm(x))


class BertNER(nn.Module):
    """完整BERT NER模型：Embedding + Transformer + MLM头 + NER头"""

    def __init__(self, vocab_size, num_labels, d_model=768, num_heads=12,
                 num_layers=3, d_ff=3072, max_len=512, dropout=0.1,
                 use_crf=False, class_weights=None):
        super().__init__()
        self.num_labels = num_labels
        self.use_crf = use_crf

        # 编码器
        self.embedding = BertEmbedding(vocab_size, d_model, max_len, dropout)
        self.layers = nn.ModuleList([
            TransformerBlock(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])

        # MLM头
        self.mlm_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
            nn.Linear(d_model, vocab_size)
        )

        # NER头
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(d_model, num_labels)

        if use_crf:
            from TorchCRF import CRF
            self.crf = CRF(num_labels)
        else:
            if class_weights is not None:
                weight = torch.tensor(class_weights, dtype=torch.float)
                self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100, weight=weight)
            else:
                self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    def encode(self, input_ids, attention_mask=None):
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x, attention_mask)
        return x

    def forward(self, input_ids, attention_mask=None, labels=None, task="ner"):
        hidden = self.encode(input_ids, attention_mask)

        if task == "mlm":
            logits = self.mlm_head(hidden)
            loss = None
            if labels is not None:
                loss = nn.CrossEntropyLoss(ignore_index=-100)(
                    logits.view(-1, logits.size(-1)), labels.view(-1))
            return loss, logits

        # ner
        logits = self.classifier(self.dropout(hidden))
        loss = None
        if labels is not None:
            if self.use_crf:
                crf_labels = labels.clone()
                crf_labels[crf_labels == -100] = 0
                loss = -self.crf(logits, crf_labels, attention_mask.bool()).mean()
            else:
                loss = self.loss_fn(logits.view(-1, self.num_labels), labels.view(-1))
        return loss, logits

    def decode(self, logits, attention_mask):
        if self.use_crf:
            return self.crf.viterbi_decode(logits, mask=attention_mask.bool())
        preds = torch.argmax(logits, dim=-1)
        return [preds[i, :mask.sum().item()].tolist() for i, mask in enumerate(attention_mask)]
