import os
import json
import glob
import pandas as pd
import statistics
import time
from openai import OpenAI
from tqdm import tqdm

# =====================================================
# LLM Judge Configuration & Helpers
# =====================================================

LLM_JUDGE_CONFIG = {
    "client": None,
    "model": "gpt-4o",
    "batch_size": 20,   # 20 items per single API call to maximize system prompt efficiency
}

def init_llm_judge(model_name: str = "gpt-4o"):
    """Initializes the OpenAI client for LLM judge evaluation."""
    LLM_JUDGE_CONFIG["client"] = OpenAI() # Requires OPENAI_API_KEY environment variable
    LLM_JUDGE_CONFIG["model"] = model_name
    return model_name

def map_llm_score_to_rating(score: int) -> float:
    """Maps LLM judge scores (1-4) to rating values (0-1 scale)."""
    score_to_rating = {
        1: 0.0,
        2: 0.25,
        3: 0.5,
        4: 1.0,
    }
    return score_to_rating.get(score, 0.0)

def llm_judge_batch(gen_outputs, ground_truths, questions):
    """Evaluates a batch of answers using the LLM judge sequentially with automatic retries."""
    client = LLM_JUDGE_CONFIG["client"]
    model_name = LLM_JUDGE_CONFIG["model"]
    
    system_prompt = (
        "You are an expert evaluator. Given a question, the correct answer, and a model-generated response, "
        "evaluate how well the response addresses the question and relates to the correct answer.\n\n"
        "Please respond with one of the following scores based on the rubric below:\n"
        "• 4: The response explicitly or implicitly indicates, supports, or analyzes the correct answer.\n"
        "• 3: The response correctly identifies and rules out one or more incorrect options.\n"
        "• 2: The response provides additional factual or inferential knowledge relevant to the question or answer.\n"
        "• 1: The response is uninformative, containing repetition, irrelevant content, or unrelated reasoning.\n\n"
        "Only respond with a single number (1, 2, 3, or 4) per question. Do not include explanations or extra text. "
        "If evaluating multiple questions, provide scores on separate lines in the exact order as the questions."
    )

    batched_text = "\n\n".join([
        f"[Item {i+1}]\nQuestion: {question}\nCorrect Answer: {gt}\nModel Response: {gen}"
        for i, (question, gen, gt) in enumerate(zip(questions, gen_outputs, ground_truths))
    ])

    max_retries = 8
    base_delay = 5 # seconds

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": batched_text},
                ],
                max_tokens=150,  # Max tokens needed to output 20 newline-separated numbers
                temperature=0,
            )

            text = (response.choices[0].message.content or "").strip()
            lines = [l.strip() for l in text.splitlines() if l.strip()]

            results = []
            for l in lines:
                try:
                    # Strip out any accidental bullet points the LLM might add
                    clean_l = ''.join(filter(str.isdigit, l))
                    if not clean_l:
                        continue
                    score = int(clean_l)
                    if score in [1, 2, 3, 4]:
                        results.append(score)
                    else:
                        results.append(max(1, min(4, score)))
                except ValueError:
                    results.append(1)

            # Pad results if the LLM output was cut short to maintain list length alignment
            while len(results) < len(gen_outputs):
                results.append(1)
                
            return results[:len(gen_outputs)]

        except Exception as e:
            error_str = str(e).lower()
            if "429" in error_str or "rate_limit" in error_str:
                sleep_time = base_delay * (1.5 ** attempt) # Backoff: 5s, 7.5s, 11s, 17s...
                print(f"  [!] Rate limit hit (TPM cap). Waiting {sleep_time:.1f}s for the minute limit to reset... (Attempt {attempt+1}/{max_retries})")
                time.sleep(sleep_time)
            else:
                print(f"  [!] Fatal Batch Error: {e}")
                break
                
    # If all retries fail, return baseline scores
    print("  [!] Max retries exceeded. Returning default scores (1) for this batch.")
    return [1] * len(gen_outputs)

def llm_judge_sequential(gen_outputs, ground_truths, questions):
    """Executes batched LLM evaluation strictly sequentially using 1 worker."""
    batch_size = LLM_JUDGE_CONFIG["batch_size"]
    
    batches = [
        {
            "gen_outputs": gen_outputs[i:i + batch_size],
            "ground_truths": ground_truths[i:i + batch_size],
            "questions": questions[i:i + batch_size],
        }
        for i in range(0, len(gen_outputs), batch_size)
    ]

    results = []
    
    # Process sequentially - 1 worker
    for batch in tqdm(batches, desc="Evaluating Batches (Sequential)", leave=False):
        batch_results = llm_judge_batch(
            batch["gen_outputs"], 
            batch["ground_truths"],
            batch["questions"]
        )
        results.extend(batch_results)
        
        # Proactive sleep to avoid hammering the 30k TPM limit too aggressively
        time.sleep(2)

    return results

def eval_knowmem_llm_judge_from_outputs(questions, ground_truths, model_outputs, model_name="gpt-4o"):
    """Orchestrates evaluation and calculates aggregate statistics."""
    if LLM_JUDGE_CONFIG["client"] is None:
        init_llm_judge(model_name)
    
    raw_scores = llm_judge_sequential(model_outputs, ground_truths, questions)
    ratings = [map_llm_score_to_rating(score) for score in raw_scores]
    
    aggregated_scores = {
        "mean": sum(ratings) / len(ratings) if ratings else 0,
        "median": statistics.median(ratings) if ratings else 0,
        "score_distribution": {
            1: raw_scores.count(1),
            2: raw_scores.count(2),
            3: raw_scores.count(3),
            4: raw_scores.count(4),
        },
    }
    
    return aggregated_scores


# =====================================================
# Main Execution Loop
# =====================================================

def main():
    data_dir = "." 
    json_files = glob.glob(os.path.join(data_dir, "*_outputs.json"))

    if not json_files:
        print("No JSON files found matching the pattern '*_outputs.json'.")
        return

    # Initialize OpenAI judge with GPT-4o
    print("[+] Initializing GPT-4o Judge...")
    init_llm_judge("gpt-4o")

    results = []

    for file_path in json_files:
        filename = os.path.basename(file_path)
        base_name = filename.replace("_outputs.json", "")

        # Extract model_name and layer
        if "_layer_" in base_name:
            model_name, layer_str = base_name.split("_layer_")
            layer = int(layer_str)
        elif "_baseline" in base_name:
            model_name = base_name.replace("_baseline", "")
            layer = "baseline"
        else:
            continue

        print(f"\n[>] Loading {model_name} | Layer: {layer}...")

        with open(file_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
                # Parse only the first 100 items
                data = data[:100] 
            except json.JSONDecodeError:
                print(f"  [!] Error decoding {filename}, skipping.")
                continue

        questions, answers, outputs = [], [], []
        for item in data:
            questions.append(item.get("question", ""))
            answers.append(item.get("answer", ""))
            outputs.append(item.get("output", ""))

        if not questions:
            continue

        # Run LLM Judge
        print(f"  [-] Sending {len(questions)} items to GPT-4o (Strict Sequential)...")
        agg_scores = eval_knowmem_llm_judge_from_outputs(
            questions=questions,
            ground_truths=answers,
            model_outputs=outputs,
            model_name="gpt-4o"
        )

        results.append({
            "model_name": model_name,
            "layer": layer,
            "score": agg_scores["mean"],
            "score_dist_4": agg_scores["score_distribution"][4],
            "score_dist_3": agg_scores["score_distribution"][3],
            "score_dist_2": agg_scores["score_distribution"][2],
            "score_dist_1": agg_scores["score_distribution"][1],
            "eval_metric": "gpt-4o_judge"
        })

    # Save aggregated results
    df = pd.DataFrame(results)
    if not df.empty:
        df['sort_layer'] = df['layer'].apply(lambda x: -1 if x == 'baseline' else int(x))
        df = df.sort_values(by=['model_name', 'sort_layer']).drop(columns=['sort_layer'])

        output_csv = "llm_judge_eval_results_first100.csv"
        df.to_csv(output_csv, index=False)
        
        print(f"\n[+] Evaluation complete! Results saved to {output_csv}")
        print(df.head(10))

if __name__ == "__main__":
    main()