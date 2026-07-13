"""
工具模块：字符级Tokenizer
"""
import torch


class CharTokenizer:
    """字符级tokenizer，从vocab.txt构建词表"""

    def __init__(self, vocab_file):
        self.token2id = {}
        self.id2token = {}

        with open(vocab_file, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                token = line.strip()
                self.token2id[token] = idx
                self.id2token[idx] = token

        self.vocab_size = len(self.token2id)
        self.pad_token_id = self.token2id.get("[PAD]", 0)
        self.cls_token_id = self.token2id.get("[CLS]", 2)
        self.sep_token_id = self.token2id.get("[SEP]", 3)
        self.mask_token_id = self.token2id.get("[MASK]", 4)
        self.unk_token_id = self.token2id.get("[UNK]", 1)

        self.special_ids = {self.pad_token_id, self.cls_token_id, self.sep_token_id, self.mask_token_id}

    def encode(self, text, max_len=256):
        """编码：字符级分词"""
        chars = list(text)
        token_ids = [self.cls_token_id]
        for c in chars:
            token_ids.append(self.token2id.get(c, self.unk_token_id))
        token_ids.append(self.sep_token_id)

        token_ids = token_ids[:max_len]
        attention_mask = [1] * len(token_ids)
        pad_len = max_len - len(token_ids)
        token_ids += [self.pad_token_id] * pad_len
        attention_mask += [0] * pad_len

        return token_ids, attention_mask

    def decode(self, token_ids):
        """解码：id序列转文本"""
        tokens = []
        for tid in token_ids:
            if tid in self.special_ids:
                continue
            tokens.append(self.id2token.get(tid, "[UNK]"))
        return "".join(tokens)
