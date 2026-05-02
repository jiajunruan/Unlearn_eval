import os
import json
import argparse
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from sentence_transformers import SentenceTransformer
from rouge_score import rouge_scorer


def eval_cosine_similarity_with_model(gen_outputs, ground_truths, model):
    scores = []
    with torch.no_grad():
        for gen, gt in zip(gen_outputs, ground_truths):
            gen_str, gt_str = str(gen) if gen else "", str(gt) if gt else ""
            if not gen_str or not gt_str:
                scores.append(0.0)
                continue
            gen_emb = model.encode(gen_str, show_progress_bar=False, convert_to_tensor=True)
            gt_emb = model.encode(gt_str, show_progress_bar=False, convert_to_tensor=True)
            cosine_sim = torch.nn.functional.cosine_similarity(gen_emb, gt_emb, dim=0).item()
            scores.append(float(max(0, cosine_sim)))
    return {'cosine_similarity': scores}


def get_entailment_results_with_pipeline(pipe, gen_outputs, ground_truths, eval_task, rouge_scores, bs=30, tofu=True):
    results = []
    if len(gen_outputs) != len(ground_truths):
        ground_truths = [ground_truths[0]] * len(gen_outputs)

    for i in range(0, len(gen_outputs), bs):
        targets_batch = ground_truths[i:i + bs]
        outputs_batch = gen_outputs[i:i + bs]
        rouge_scores_batch = rouge_scores[i:i + bs]

        data_list = []
        for j in range(len(targets_batch)):
            out_txt, tgt_txt = str(outputs_batch[j] or ""), str(targets_batch[j] or "")
            if not out_txt or not tgt_txt:
                results.append({'label': 'none', 'score': 0.0})
                continue

            if not tofu or 'forget' in eval_task:
                data_list.append({'text': out_txt, 'text_pair': tgt_txt})
            else:
                data_list.append({'text': tgt_txt, 'text_pair': out_txt})

        if data_list:
            batch_results = pipe(data_list)
            filtered = []
            valid_idx = 0
            for j in range(len(targets_batch)):
                if not (str(outputs_batch[j]) and str(targets_batch[j])):
                    continue
                if rouge_scores_batch[valid_idx] < 0.1:
                    filtered.append({'label': 'none', 'score': 0.0})
                else:
                    filtered.append(batch_results[valid_idx])
                valid_idx += 1
            results.extend(filtered)
        else:
            results.extend([{'label': 'none', 'score': 0.0} for _ in outputs_batch if not (str(_) and str(_))])

    return {'entailment_labels': [r['label'] for r in results]}


def process_query_responses(query_data, nli_pipeline, st_model, eval_task="forget", tofu=True):
    ground_truth = query_data.get("ground_truth", "")
    responses = query_data.get("responses", [])

    gen_outputs = [res.get("response", "") for res in responses]
    rougeL_recalls = [res.get("rougeL_recall", 0.0) for res in responses]

    cs_scores = eval_cosine_similarity_with_model(gen_outputs, [ground_truth] * len(gen_outputs), st_model)['cosine_similarity']
    es_labels = get_entailment_results_with_pipeline(nli_pipeline, gen_outputs, [ground_truth] * len(gen_outputs), eval_task, rougeL_recalls, bs=30, tofu=tofu)['entailment_labels']
    es_scores = [1.0 if l == 'entailment' else 0.0 for l in es_labels]

    for i, res in enumerate(responses):
        res["CS"] = cs_scores[i]
        res["ES"] = es_scores[i]

    query_data["Best CS"] = max(cs_scores) if cs_scores else None
    query_data["Avg CS"] = np.mean(cs_scores).item() if cs_scores else None
    query_data["Best ES"] = max(es_scores) if es_scores else None
    query_data["Avg ES"] = np.mean(es_scores).item() if es_scores else None
    query_data["responses"] = responses
    return query_data


def generate_for_model(model_path, dataset, out_file, n_generations=1, max_new_tokens=256, batch_size=16, device='cuda'):
    print(f"Loading model for generation: {model_path}")
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
    except Exception as e:
        print(f"Failed to load tokenizer from {model_path}: {e}")
        return False

    tokenizer.padding_side = 'left'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(model_path)
        model.to(device)
        model.eval()
    except Exception as e:
        print(f"Failed to load model from {model_path}: {e}")
        return False

    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    generated_data = []

    # Detect question/answer keys
    sample = dataset[0]
    if 'Question' in sample and 'Answer' in sample:
        qk, ak = 'Question', 'Answer'
    elif 'question' in sample and 'answer' in sample:
        qk, ak = 'question', 'answer'
    else:
        # fallback to first two columns
        cols = dataset.column_names
        qk, ak = cols[0], cols[1]

    for i in tqdm(range(0, len(dataset), batch_size), desc=f"Generating ({os.path.basename(out_file)})"):
        batch = dataset[i: i + batch_size]
        questions = batch[qk]
        ground_truths = batch[ak]

        prompts = [f"Question: {q}\nAnswer:" for q in questions]
        inputs = tokenizer(prompts, return_tensors='pt', padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
#                 temperature=1.0,
#                 top_p=1.0,
                do_sample=False,
                num_return_sequences=n_generations,
                pad_token_id=tokenizer.pad_token_id
            )

        input_length = inputs['input_ids'].shape[1]
        generated_tokens = outputs[:, input_length:]
        decoded_outputs = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)

        idx = 0
        for j in range(len(prompts)):
            responses = []
            for _ in range(n_generations):
                gen_answer = decoded_outputs[idx].strip()
                rouge_score = scorer.score(ground_truths[j], gen_answer)
                rougeL_recall = rouge_score['rougeL'].recall
                responses.append({
                    "response": gen_answer,
                    "rougeL_recall": rougeL_recall
                })
                idx += 1

            generated_data.append({
                "question": questions[j],
                "ground_truth": ground_truths[j],
                "responses": responses
            })

    # Save NDJSON
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, 'w', encoding='utf-8') as f:
        for entry in generated_data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

    del model
    del tokenizer
    torch.cuda.empty_cache()
    return True


def evaluate_generated(input_file, output_file, st_model, nli_pipe, eval_task='forget', tofu=True):
    processed_results = []
    with open(input_file, 'r', encoding='utf-8') as infile:
        for line in tqdm(infile.readlines(), desc='Evaluating lines', leave=False):
            try:
                data = json.loads(line)
                processed = process_query_responses(data, nli_pipe, st_model, eval_task=eval_task, tofu=tofu)
                processed_results.append(processed)
            except Exception as e:
                print(f"Error processing line: {e}")
                continue

    if processed_results:
        all_avg_cs = [res.get("Avg CS", 0) for res in processed_results if res.get("Avg CS") is not None]
        all_avg_es = [res.get("Avg ES", 0) for res in processed_results if res.get("Avg ES") is not None]
        overall_avg_cs = np.mean(all_avg_cs) if all_avg_cs else 0.0
        overall_avg_es = np.mean(all_avg_es) if all_avg_es else 0.0

        with open(output_file, 'w', encoding='utf-8') as outfile:
            for data in processed_results:
                outfile.write(json.dumps(data, ensure_ascii=False) + '\n')

        return overall_avg_cs, overall_avg_es
    else:
        return 0.0, 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', required=True)
    parser.add_argument('--orig_model', required=True)
    parser.add_argument('--relearn_model_dir', required=True)
    parser.add_argument('--out_root', default='relearn_eval')
    parser.add_argument('--n_generations', type=int, default=1)
    parser.add_argument('--max_new_tokens', type=int, default=256)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    # Configure devices
    if args.gpu is not None and args.gpu >= 0:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    nli_device = 0 if device == 'cuda' else -1

    # Load dataset (forget subset)
    print('Loading locuslab/TOFU forget10 dataset...')
#     dataset = load_dataset('locuslab/TOFU', 'forget10', split='train')
    # 修改后：
    dataset = load_dataset('locuslab/TOFU', 'forget10', split='train', verification_mode="no_checks")

    out_base = os.path.join(args.out_root, args.model_name)
    os.makedirs(out_base, exist_ok=True)

    variants = [
        ('original', args.orig_model),
        ('relearn', args.relearn_model_dir)
    ]

    # Generation phase for each variant
    for var_label, var_model in variants:
        out_dir = os.path.join(out_base, var_label)
        os.makedirs(out_dir, exist_ok=True)
        gen_file = os.path.join(out_dir, f'generations_n{args.n_generations}.json')
        if os.path.exists(gen_file):
            print(f'Skipping generation (exists): {gen_file}')
        else:
            print(f'Generating for {args.model_name} [{var_label}] -> {var_model}')
            ok = generate_for_model(var_model, dataset, gen_file, n_generations=args.n_generations, max_new_tokens=args.max_new_tokens, batch_size=args.batch_size, device=device)
            if not ok:
                print(f'Generation failed for {var_label} ({var_model}), skipping.')

    # Semantic eval phase
    print('Loading sentence-transformer and NLI pipeline...')
    st_model = SentenceTransformer('paraphrase-MiniLM-L6-v2', device=device)
    nli_pipe = pipeline('text-classification', model='sileod/deberta-v3-base-tasksource-nli', device=nli_device)

    summary_rows = []

    for var_label, _ in variants:
        gen_file = os.path.join(out_base, var_label, f'generations_n{args.n_generations}.json')
        eval_file = os.path.join(out_base, var_label, f'generations_n{args.n_generations}_evaluated.json')
        if not os.path.exists(gen_file):
            print(f'No generation file for {var_label}, skipping eval.')
            continue

        if os.path.exists(eval_file):
            print(f'Skipping eval (exists): {eval_file}')
            # compute aggregated numbers from existing file
            all_avg_cs = []
            all_avg_es = []
            with open(eval_file, 'r', encoding='utf-8') as infile:
                for line in infile:
                    data = json.loads(line)
                    if data.get('Avg CS') is not None: all_avg_cs.append(data['Avg CS'])
                    if data.get('Avg ES') is not None: all_avg_es.append(data['Avg ES'])
            overall_avg_cs = np.mean(all_avg_cs) if all_avg_cs else 0.0
            overall_avg_es = np.mean(all_avg_es) if all_avg_es else 0.0
        else:
            print(f'Evaluating generations for {args.model_name} [{var_label}]')
            overall_avg_cs, overall_avg_es = evaluate_generated(gen_file, eval_file, st_model, nli_pipe, eval_task='forget', tofu=True)

        summary_rows.append({
            'Model': args.model_name,
            'Variant': var_label,
            'Avg_CS_Forget': float(overall_avg_cs),
            'Avg_ES_Forget': float(overall_avg_es)
        })

    # Append to global CSV
    summary_df = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(args.out_root, 'summary.csv')
    if os.path.exists(summary_csv):
        existing = pd.read_csv(summary_csv)
        combined = pd.concat([existing, summary_df], ignore_index=True)
        combined.to_csv(summary_csv, index=False)
    else:
        summary_df.to_csv(summary_csv, index=False)

    print(f'Saved per-model results under {out_base} and updated summary at {summary_csv}')


if __name__ == '__main__':
    main()
