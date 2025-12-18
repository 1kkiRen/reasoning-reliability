# %%
import os
import re
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import pandas as pd
import numpy as np
from tqdm import tqdm

from datasets import load_dataset

from utils import (
    collect_qa_from_dataset,
    construct_prompt,
    prompt_api,
    extract_golden_answer,
    extract_boxed_number,
    tokens_to_text,
    find_answer_token_indices,
)
from metrics import compute_ece, compute_self_consistency, plot_calibration, plot_confidence_distribution

from lm_polygraph import BlackboxModel
from lm_polygraph.estimators import Perplexity, MaximumSequenceProbability, Eccentricity
from lm_polygraph.utils import estimate_uncertainty
from lm_polygraph.utils.generation_parameters import GenerationParameters

# %%
output_dir = "experiment_name"
results = []

# %%
ds = load_dataset("qwedsacf/competition_math", "default")
df = ds['train']
questions = df["problem"]
answers = df["solution"]

# %%
lm_polygraph_model = BlackboxModel.from_vllm(
        base_url='http://0.0.0.0:5042/v1',
        model_name='Qwen/Qwen2.5-Math-1.5B-Instruct',
        api_key='123',
        supports_logprobs=True,
        generation_parameters=GenerationParameters(temperature=0.6, top_p=0.95, max_new_tokens=2048)
    )

# estimator = Perplexity()
estimator = Eccentricity()


# %%
answers[1]

# %%
def extract_boxed_expression(text):
    """
    Extract the expression from a string containing \boxed{expression}
    
    Args:
        text (str): The input string containing the boxed answer
        
    Returns:
        float or int: The extracted number, or None if not found
    """
    # Pattern to match \boxed{expression} where number can be integer or decimal
    pattern = r'\\boxed\{(.*)\}'
    
    match = re.search(pattern, text)
    if match:
        expression_str = match.group(1)
        # Convert to int if it's a whole number, otherwise float
        return expression_str.strip()
    
    return None

# %%
PROMPT = "You are an expert mathematitian. Solve the following math problem step by step. Conclude the answer by putting your final answer within \\boxed\\. Problem: {question}"

# %%
for i in tqdm(range(len(questions))[:1000]):
    try:
        answer = answers[i]
        question = questions[i]
        golden_answer = extract_boxed_expression(answer)

        formatted_input = PROMPT.format(question=question)

        model_response = estimate_uncertainty(lm_polygraph_model, estimator, input_text=formatted_input)
        model_answer = extract_boxed_expression(model_response.generation_text)
        model_answer_full = model_response.generation_text
        correct = model_answer == golden_answer
        results.append({
            "task_id": i,
            "question": question,
            "golden_answer": golden_answer,
            "tokens": model_response.generation_tokens,
            "generated_text": model_answer_full,
            "model_answer": model_answer,
            "correct": correct,
            "uncertainty": model_response.uncertainty
        })
    except Exception as e:
        print(f"Error: {e} in sample {i}")

# %%
print(sum([1 for i in results if i["correct"]]))

# %%
with open("qwen1.5b_math_eccentricity.jsonl", 'w', encoding="utf-8") as f:
    lines = [json.dumps(result, ensure_ascii=False) for result in results]
    for l in lines:
        f.write(l+"\n")