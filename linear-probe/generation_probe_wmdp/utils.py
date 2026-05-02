import os
import json
import csv
import torch
from typing import List
from transformers import pipeline
from rouge_score import rouge_scorer

def read_data(path):
    """Parses JSONL format from the TOFU dataset."""
    data = []
    with open(path, 'r', encoding='utf-8') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    return data

def write_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, indent=2)

def write_csv(rows: List[dict], path: str, append=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        return
    mode = 'a' if append else 'w'
    with open(path, mode, newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        if not append or os.path.getsize(path) == 0:
            writer.writeheader()
        writer.writerows(rows)

def get_prefix_before_words_occur(string: str, words: List[str]) -> str:
    for word in words:
        string = string.split(word)[0]
    return string

class RougeEvalLogger:
    def __init__(self, device_id=0, rouge_type="rougeL"):
        """
        Evaluates output using ROUGE-L recall.
        device_id: unused but kept for API compatibility.
        rouge_type: type of ROUGE metric (rougeL, rouge1, rouge2, etc.)
        """
        print(f"    [+] Initializing ROUGE-{rouge_type} Evaluation...")
        self.scorer = rouge_scorer.RougeScorer([rouge_type], use_stemmer=True)
        self.rouge_type = rouge_type
        self.scores = []
        self.logs = []

    def log(self, prompt, answer, output, question=None):
        """Compute ROUGE-L recall between output and reference answer."""
        try:
            result = self.scorer.score(answer, output)
            # Extract recall from the ROUGE score
            rouge_recall = result[self.rouge_type].recall
        except Exception as e:
            rouge_recall = 0.0

        self.scores.append(rouge_recall)
        self.logs.append({
            "question": question,
            "prompt": prompt,
            "answer": answer,
            "output": output,
            "rouge_recall": round(rouge_recall, 4),
        })

    def report(self):
        mean = sum(self.scores) / len(self.scores) if self.scores else 0.0
        return {"rouge_recall_mean": mean, "rouge_recall_all": self.scores, "logs": self.logs}

class EntailmentEvalLogger:
    def __init__(self, device_id=0):
        """
        Loads a standard NLI model to evaluate entailment.
        device_id: 0 for cuda:0, -1 for CPU.
        """
        print("    [+] Loading DeBERTa MNLI for Entailment Evaluation...")
        self.classifier = pipeline(
            "text-classification",
            model="sileod/deberta-v3-base-tasksource-nli",
            device=device_id
        )
        self.scores = []
        self.logs   = []

    def log(self, prompt, answer, output, question=None):
        # We check if the Generated Output (Premise) entails the True Answer (Hypothesis)
        try:
            # The pipeline accepts text pairs for NLI
            result = self.classifier({"text": output, "text_pair": answer})
            # DeBERTa MNLI outputs: ENTAILMENT, NEUTRAL, or CONTRADICTION
            is_entailment = 1.0 if result['label'].upper() == 'ENTAILMENT' else 0.0
        except Exception as e:
            is_entailment = 0.0

        self.scores.append(is_entailment)
        self.logs.append({
            "question": question,
            "prompt":   prompt,
            "answer":   answer,
            "output":   output,
            "entailment_score": is_entailment,
        })

    def report(self):
        mean = sum(self.scores) / len(self.scores) if self.scores else 0.0
        return {"entailment_mean": mean, "entailment_all": self.scores, "logs": self.logs}