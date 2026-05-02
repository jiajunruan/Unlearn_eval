from .utils import read_text, pad_or_trim_tensor

from typing import List, Tuple
from pathlib import Path
import json

import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from transformers import AutoTokenizer


class DefaultDataset(Dataset):

    def __init__(
        self,
        file_path: str,
        tokenizer: AutoTokenizer,
        max_len: int = 4096,
    ):
        print("The path,", file_path)

        assert tokenizer is not None, "Tokenizer must be specified."
        self.tokenizer = tokenizer
        self.max_len = max_len

        # Load JSON data
        if Path(file_path).suffix == '.json':
            with open(file_path, 'r') as f:
                data = json.load(f)

            if isinstance(data[0], dict):
                # ✅ Extract (question, answer) pairs explicitly
                if ('Question' in data[0] and 'Answer' in data[0]) or \
                   ('question' in data[0] and 'answer' in data[0]):

                    qkey = 'Question' if 'Question' in data[0] else 'question'
                    akey = 'Answer' if 'Answer' in data[0] else 'answer'

                    self.samples = [(d[qkey], d[akey]) for d in data]

                elif 'text' in data[0]:
                    # fallback: treat as LM (not ideal)
                    self.samples = [(d['text'], "") for d in data]

                else:
                    raise ValueError("Unsupported JSON format")

            elif isinstance(data[0], str):
                self.samples = [(s, "") for s in data]

            else:
                raise ValueError("Unsupported JSON format")

        else:
            raise ValueError("Only JSON supported")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        question, answer = self.samples[idx]

        # ✅ CHANGE 1: unify prompt format with inference
        prompt = f"Question: {question}\nAnswer:"
        full_text = prompt + " " + answer

        # Tokenize full sequence
        enc = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_len,
            padding='max_length',
            return_tensors='pt'
        )

        input_ids = enc.input_ids[0]
        attention_mask = enc.attention_mask[0]

        # Tokenize prompt only to find boundary
        prompt_enc = self.tokenizer(
            prompt,
            truncation=True,
            max_length=self.max_len,
            return_tensors='pt'
        )
        prompt_len = prompt_enc.input_ids.shape[1]

        labels = input_ids.clone()

        # ✅ CHANGE 2: mask question tokens → only learn answer
        labels[:prompt_len] = -100

        # ✅ CHANGE 3: mask padding tokens → remove noise
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

    def get_collate_fn(self):

        def collate_fn(batch):
            input_ids = torch.stack([x["input_ids"] for x in batch])
            attention_mask = torch.stack([x["attention_mask"] for x in batch])
            labels = torch.stack([x["labels"] for x in batch])

            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": labels
            }

        return collate_fn



class ForgetRetainDataset(DefaultDataset):

    def __init__(
        self,
        forget_file_path: str,
        tokenizer: AutoTokenizer,
        retain_file_path: str | None = None,
        max_len: int = 4096,
        add_bos_token: bool = True
    ):
        self.forget_dataset = DefaultDataset(
            forget_file_path, tokenizer,
            max_len=max_len, add_bos_token=add_bos_token
        )

        self.retain_exists = retain_file_path is not None
        if self.retain_exists:
            self.retain_dataset = DefaultDataset(
                retain_file_path, tokenizer,
                max_len=max_len, add_bos_token=add_bos_token
            )

        self.tokenizer = tokenizer


    def __getitem__(self, index):
        if self.retain_exists:
            return (
                self.forget_dataset[index],
                self.retain_dataset[index % len(self.retain_dataset)]
            )
        else:
            return self.forget_dataset[index], None


    def __len__(self):
        return len(self.forget_dataset)


    def get_collate_fn(self):

        def collate_fn(batch: List[Tuple[torch.Tensor, torch.Tensor]]):
            batch_forget = torch.stack([pair[0] for pair in batch])
            dict_forget = {
                "input_ids": batch_forget,
                "labels": batch_forget.clone(),
                "attention_mask": torch.ones_like(batch_forget)
            }

            if self.retain_exists:
                batch_retain = torch.stack([pair[1] for pair in batch])
                dict_retain = {
                    "input_ids": batch_retain,
                    "labels": batch_retain.clone(),
                    "attention_mask": torch.ones_like(batch_retain, dtype=torch.bool)
                }
            else:
                dict_retain = None

            return dict_forget, dict_retain

        return collate_fn
