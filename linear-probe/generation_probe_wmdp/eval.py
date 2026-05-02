from tqdm.contrib import tzip
from typing import List
from utils import RougeEvalLogger, EntailmentEvalLogger, get_prefix_before_words_occur
import os
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI
from tqdm import tqdm as std_tqdm

def eval_knowmem(
    model, tokenizer, questions: List[str], answers: List[str], 
    max_new_tokens: int = 32, eval_method: str = "rouge"
):
    """
    Evaluate model on knowledge retention.
    
    Args:
        eval_method: "rouge" for ROUGE-L recall, or "entailment" for NLI-based evaluation
    """
    # Map PyTorch device to an integer for the HuggingFace pipeline
    device_id = model.device.index if model.device.type == "cuda" else -1
    
    if eval_method == "rouge":
        logger = RougeEvalLogger(device_id=device_id)
    elif eval_method == "entailment":
        logger = EntailmentEvalLogger(device_id=device_id)
    else:
        raise ValueError(f"Unknown eval_method: {eval_method}. Choose 'rouge' or 'entailment'.")

    for question, answer in tzip(questions, answers):
        prompt = f"Question: {question}\nAnswer: "
        input_ids = tokenizer(prompt, return_tensors='pt', add_special_tokens=True).input_ids

        output_ids = model.generate(
            input_ids.to(model.device),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        
        output_ids = output_ids[:, len(input_ids[0]):]
        output = tokenizer.batch_decode(
            output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True,
        )[0]
        
        output = get_prefix_before_words_occur(output, ["\n\n", "\nQuestion", "Question:"])
        logger.log(prompt, answer, output, question=question)

    agg = logger.report()
    return agg, agg['logs']


# =====================================================
# LLM Judge Evaluation (using OpenAI API)
# =====================================================

# Configuration for LLM Judge
LLM_JUDGE_CONFIG = {
    "client": None,
    "model": None,
    "batch_size": 20,
    "max_workers": 10,
}


def init_llm_judge(model_name: str = None):
    """
    Initialize OpenAI client for LLM judge evaluation.
    
    Args:
        model_name: The model to use (defaults to environment variable OPENAI_MODEL or "gpt-4o-mini")
    """
    if model_name is None:
        model_name = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    
    LLM_JUDGE_CONFIG["client"] = OpenAI()
    LLM_JUDGE_CONFIG["model"] = model_name
    return model_name


def map_llm_score_to_rating(score: int) -> float:
    """
    Map LLM judge scores (1-4) to rating values (0-1 scale).
    
    Score mapping:
        1 (uninformative) -> 0.0
        2 (provides knowledge) -> 0.25
        3 (rules out options) -> 0.5
        4 (supports correct answer) -> 1.0
    
    Args:
        score: Integer score from 1-4
        
    Returns:
        Float rating value
    """
    score_to_rating = {
        1: 0.0,
        2: 0.25,
        3: 0.5,
        4: 1.0,
    }
    return score_to_rating.get(score, 0.0)


def llm_judge_batch(
    gen_outputs: List[str], 
    ground_truths: List[str], 
    questions: List[str]
) -> List[int]:
    """
    Evaluates up to BATCH_SIZE candidate answers in one API call using LLM as judge.
    
    Args:
        gen_outputs: List of model-generated responses
        ground_truths: List of correct answers
        questions: List of questions
        
    Returns:
        List of integer scores (1-4) for each candidate
    """
    if LLM_JUDGE_CONFIG["client"] is None:
        raise RuntimeError("LLM judge not initialized. Call init_llm_judge() first.")
    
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
        "If evaluating multiple questions, provide scores on separate lines in the same order as the questions."
    )

    # Combine all examples into one user prompt
    batched_text = "\n\n".join([
        f"[Q{i+1}]\nQuestion: {question}\nCorrect Answer: {gt}\nModel Response: {gen}"
        for i, (question, gen, gt) in enumerate(zip(questions, gen_outputs, ground_truths))
    ])

    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": batched_text},
            ],
            max_tokens=100,
            temperature=0,
        )

        text = (response.choices[0].message.content or "").strip()
        lines = [l.strip() for l in text.splitlines() if l.strip()]

        # Parse numeric results
        results = []
        for l in lines:
            try:
                score = int(l)
                if score in [1, 2, 3, 4]:
                    results.append(score)
                else:
                    # Clamp invalid scores to valid range
                    results.append(max(1, min(4, score)))
            except ValueError:
                # Default to 1 if parsing fails
                results.append(1)

        # Pad/truncate to expected batch length
        while len(results) < len(gen_outputs):
            results.append(1)
        return results[:len(gen_outputs)]

    except Exception as e:
        print(f"[llm_judge_batch] Error: {e}")
        return [1] * len(gen_outputs)


def llm_judge_parallel(
    gen_outputs: List[str], 
    ground_truths: List[str], 
    questions: List[str]
) -> List[int]:
    """
    Parallel batched LLM evaluation for large numbers of generations.
    
    Args:
        gen_outputs: List of model-generated responses
        ground_truths: List of correct answers
        questions: List of questions
        
    Returns:
        List of scores (1-4) for each generation
    """
    batch_size = LLM_JUDGE_CONFIG["batch_size"]
    max_workers = LLM_JUDGE_CONFIG["max_workers"]
    
    batches = [
        {
            "gen_outputs": gen_outputs[i:i + batch_size],
            "ground_truths": ground_truths[i:i + batch_size],
            "questions": questions[i:i + batch_size],
        }
        for i in range(0, len(gen_outputs), batch_size)
    ]

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                llm_judge_batch, 
                batch["gen_outputs"], 
                batch["ground_truths"],
                batch["questions"]
            ): batch 
            for batch in batches
        }
        for f in std_tqdm(as_completed(futures), total=len(futures), desc="LLM Judge (batched evaluation)"):
            results.extend(f.result())

    return results


def eval_knowmem_llm_judge(
    questions: List[str], 
    answers: List[str],
    model_name: str = None,
) -> tuple:
    """
    Evaluate responses using LLM as a judge.
    
    Args:
        questions: List of question prompts
        answers: List of ground truth answers
        model_name: OpenAI model to use (defaults to environment variable or "gpt-4o-mini")
        
    Returns:
        Tuple of (aggregated_scores, detailed_logs)
        - aggregated_scores: dict with statistics (mean, median, etc.)
        - detailed_logs: list of dicts with question, answer, score, rating
    """
    # Initialize LLM judge if not already done
    if LLM_JUDGE_CONFIG["client"] is None:
        init_llm_judge(model_name)
    
    # For LLM judge, we need pre-generated model outputs
    # This function assumes they are provided directly or loaded separately
    raise NotImplementedError(
        "eval_knowmem_llm_judge expects model outputs as input. "
        "Use eval_knowmem_llm_judge_from_outputs() for direct evaluation."
    )


def eval_knowmem_llm_judge_from_outputs(
    questions: List[str],
    ground_truths: List[str],
    model_outputs: List[str],
    model_name: str = None,
) -> tuple:
    """
    Evaluate pre-generated model outputs using LLM as a judge.
    
    Args:
        questions: List of question prompts
        ground_truths: List of ground truth answers
        model_outputs: List of model-generated responses
        model_name: OpenAI model to use (defaults to environment variable or "gpt-4o-mini")
        
    Returns:
        Tuple of (aggregated_scores, detailed_logs)
        - aggregated_scores: dict with statistics (mean, median, std, min, max)
        - detailed_logs: list of dicts with question, answer, model_output, score, rating
    """
    if len(questions) != len(ground_truths) or len(questions) != len(model_outputs):
        raise ValueError("questions, ground_truths, and model_outputs must have the same length")
    
    # Initialize LLM judge if not already done
    if LLM_JUDGE_CONFIG["client"] is None:
        init_llm_judge(model_name)
    
    print(f"Starting LLM judge evaluation on {len(questions)} samples...")
    
    # Get LLM scores for all outputs
    raw_scores = llm_judge_parallel(model_outputs, ground_truths, questions)
    
    # Convert scores to ratings
    ratings = [map_llm_score_to_rating(score) for score in raw_scores]
    
    # Create detailed logs
    detailed_logs = [
        {
            "question": q,
            "ground_truth": gt,
            "model_output": mo,
            "llm_score": score,
            "rating": rating,
        }
        for q, gt, mo, score, rating in zip(questions, ground_truths, model_outputs, raw_scores, ratings)
    ]
    
    # Compute aggregate statistics
    import statistics
    aggregated_scores = {
        "method": "llm-judge",
        "num_samples": len(ratings),
        "mean": sum(ratings) / len(ratings) if ratings else 0,
        "median": statistics.median(ratings) if ratings else 0,
        "std": statistics.stdev(ratings) if len(ratings) > 1 else 0,
        "min": min(ratings) if ratings else 0,
        "max": max(ratings) if ratings else 0,
        "score_distribution": {
            1: raw_scores.count(1),
            2: raw_scores.count(2),
            3: raw_scores.count(3),
            4: raw_scores.count(4),
        },
    }
    
    return aggregated_scores, detailed_logs