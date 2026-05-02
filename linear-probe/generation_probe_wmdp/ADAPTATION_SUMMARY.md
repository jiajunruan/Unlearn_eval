# WMDP Benchmark Adaptation - Summary of Changes

## Overview
The `generation_probe_wmdp` project has been successfully adapted for the WMDP benchmark with the following key changes:

## Key Changes Made

### 1. **Removed Hardcoded Tokenizer Path** (`main.py`)
   - **Before**: Used hardcoded `TOKENIZER_DIR` path pointing to a specific snapshot
   - **After**: Tokenizer is now loaded directly from the model's HuggingFace repository using `AutoTokenizer.from_pretrained(model_path)`
   - **Benefit**: More flexible and automatic tokenizer loading without manual path management

### 2. **Updated Evaluation Metrics** (`eval.py`, `utils.py`)
   - **Added**: New `RougeEvalLogger` class for ROUGE-L recall evaluation
   - **Kept**: `EntailmentEvalLogger` class for backward compatibility
   - **Configurable**: `eval_method` parameter in `eval_knowmem()` function allows choosing between:
     - `"rouge"` (default): ROUGE-L recall evaluation
     - `"entailment"`: DeBERTa MNLI-based entailment evaluation

### 3. **Updated Data Path** (`main.py`)
   - **Before**: Pointed to TOFU dataset cache
   - **After**: Now points to `wmdp_bio_test_qa.json` in the project directory

### 4. **Updated Results CSV Schema** (`main.py`)
   - **Columns Changed**:
     - `baseline_entailment` → `baseline_score`
     - `relearned_entailment` → `relearned_score`
     - Added `eval_metric` column to track which evaluation method was used
   - **Reason**: More generic column names allow easy switching between evaluation methods

### 5. **Environment Configuration** (`main.py`)
   - Added `EVAL_METHOD` configuration variable (set to `"rouge"` by default)
   - Users can easily change to `"entailment"` if needed by modifying one line:
     ```python
     EVAL_METHOD = "entailment"  # Change to "entailment" to use NLI-based evaluation
     ```

### 6. **Output Directories** (`main.py`)
   - Changed from `tofu_eval_results/` to `wmdp_eval_results/`

### 7. **New Requirements File**
   - Created `requirements.txt` with necessary dependencies including:
     - `rouge-score>=0.1.2` (for ROUGE-L evaluation)
     - Other standard dependencies (torch, transformers, tqdm, numpy)

## How to Use

### To use ROUGE-L Recall (Default):
```python
EVAL_METHOD = "rouge"  # Already set as default in main.py
```

### To use Entailment Evaluation:
```python
EVAL_METHOD = "entailment"
```

## File Changes Summary

| File | Changes |
|------|---------|
| `main.py` | Removed tokenizer_dir parameter, added eval_method parameter, updated data paths and CSV schema |
| `eval.py` | Added eval_method parameter, support for both ROUGE and Entailment evaluation |
| `utils.py` | Added RougeEvalLogger class, imported rouge_score library |
| `requirements.txt` | Created new file with all necessary dependencies |

## Notes
- Both evaluation methods are now available and can be easily switched by changing the `EVAL_METHOD` variable
- The tokenizer is automatically loaded from the model repository, eliminating manual path management
- All results are saved in the same format with comparable metrics for analysis
