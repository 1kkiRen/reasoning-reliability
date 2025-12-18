import pandas as pd
import numpy as np
import requests
import re
import math 
from tqdm.notebook import tqdm
from collections import Counter


def collect_qa_from_dataset(df, n_problems=10):
    questions =[]
    answers = []
    for i in range(n_problems):
        row = df.iloc[i]
        question = row["question"]
        answer = row["answer"]
        questions.append(question)
        answers.append(answer)
    
    return questions, answers

def construct_prompt(prompt_template, math_problem):
    return prompt_template.format(question=math_problem)

def prompt_api(prompt, model_name=None, base_url="http://0.0.0.0:5042/v1", 
               max_tokens=512, temperature=0.6, top_p=0.95, use_chat=False):
    """
    Call vLLM API to get completions with logprobs.
    
    Args:
        prompt: The prompt text
        model_name: Model name (required for vLLM)
        base_url: Base URL for the vLLM server
        max_tokens: Maximum tokens to generate
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        use_chat: Whether to use chat/completions endpoint instead of completions
        
    Returns:
        JSON response from the API
    """
    if use_chat:
        # Use chat completions endpoint
        url = f"{base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        data = {
            "model": model_name,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "logprobs": True,
            "top_logprobs": 1,
            "stream": False
        }
    else:
        # Use completions endpoint
        url = f"{base_url}/completions"
        headers = {"Content-Type": "application/json"}
        data = {
            "prompt": prompt,
            "model": model_name,  # vLLM requires model parameter
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "logprobs": 1,
            "stream": False
        }
    
    try:
        response = requests.post(url, headers=headers, json=data, timeout=60)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.HTTPError as e:
        error_msg = f"HTTP {e.response.status_code}: {e.response.text}"
        if e.response.status_code == 400:
            # Try with chat endpoint if completions fails
            if not use_chat and model_name:
                print(f"Warning: Completions endpoint failed, trying chat endpoint...")
                return prompt_api(prompt, model_name, base_url, max_tokens, 
                                 temperature, top_p, use_chat=True)
        raise Exception(f"API call failed: {error_msg}") from e
    except requests.exceptions.RequestException as e:
        raise Exception(f"Request failed: {str(e)}") from e

def extract_golden_answer(text):
    return text.split("####")[-1].strip()

def extract_boxed_number(text):
    """
    Extract the number from a string containing \boxed{number}
    
    Args:
        text (str): The input string containing the boxed answer
        
    Returns:
        float or int: The extracted number, or None if not found
    """
    # Pattern to match \boxed{number} where number can be integer or decimal
    pattern = r'\\boxed\{([-+]?\d*\.?\d+)\}'
    
    match = re.search(pattern, text)
    if match:
        number_str = match.group(1)
        # Convert to int if it's a whole number, otherwise float
        try:
            if '.' in number_str:
                return float(number_str)
            else:
                return int(number_str)
        except ValueError:
            return number_str  # Return as string if conversion fails
    
    return None

def tokens_to_text(tokens):
    return "".join(tokens)

def token_char_spans(tokens):
    spans = []
    pos = 0
    for t in tokens:
        spans.append((pos, pos + len(t)))
        pos += len(t)
    
    return spans

def find_answer_token_indices(tokens):
    text = tokens_to_text(tokens)
    spans = token_char_spans(tokens)
    pred_answer = str(extract_boxed_number(text))
    if pred_answer is None:
        return []  # no number predicted
    idx = text.rfind(pred_answer)
    if idx != -1:
        ans_start, ans_end = idx, idx + len(pred_answer)
        indices = [i for i,(start,end) in enumerate(spans) if not (end <= ans_start or start >= ans_end)]
        return indices
    
    return []

def collect_confidences_from_model(prompt: str, questions: list, raw_gold_asnwers: list, 
                                   confidence_level="seq", model_name=None, 
                                   base_url="http://0.0.0.0:5042/v1", use_chat=False):
    """
    Receives prompt for the model, math problems and gold_answers from the dataset.
    Confidence_level: either "seq" for sequence level or "EM" for Exact-Match when only logprobs of final answer tokens are taken into account.
    Outputs model's confidences, predicted answers and correctness labels calculated on exact-match or sequence level of logprobs.
    
    Args:
        prompt: Prompt template
        questions: List of questions
        raw_gold_asnwers: List of raw gold answers
        confidence_level: "seq" or "EM"
        model_name: Model name (required for vLLM)
        base_url: Base URL for the vLLM server
        use_chat: Whether to use chat/completions endpoint
        
    Returns:
        Tuple of (confidences, correctness, pred_answers)
    """
    confidences, correctness, pred_answers = [], [], []
    for i in tqdm(range(len(questions)), desc="Collecting confidences"):
        try:
            gold_answer = str(extract_golden_answer(raw_gold_asnwers[i]))
            question = questions[i]
            final_prompt = construct_prompt(prompt, question)
            
            # Call API with model parameters
            response = prompt_api(
                final_prompt,
                model_name=model_name,
                base_url=base_url,
                use_chat=use_chat,
            )
            
            # Extract tokens and logprobs
            tokens = []
            token_logprobs = []
            text = ""
            
            if "choices" in response and len(response["choices"]) > 0:
                choice = response["choices"][0]
                
                # Get text
                if "text" in choice:
                    text = choice["text"]
                elif "message" in choice:
                    text = choice["message"]["content"]
                
                # Get logprobs
                if "logprobs" in choice and choice["logprobs"]:
                    logprobs = choice["logprobs"]
                    if "tokens" in logprobs:
                        tokens = logprobs["tokens"]
                        token_logprobs = logprobs.get("token_logprobs", [])
                    elif "content" in logprobs:
                        content = logprobs["content"]
                        tokens = [item.get("token", "") for item in content]
                        token_logprobs = [item.get("logprob", 0.0) for item in content]
            
            if not text and tokens:
                text = tokens_to_text(tokens)
            
            pred_answer = str(extract_boxed_number(text))
            pred_answers.append(pred_answer)

            if confidence_level == "EM":
                answer_indices = find_answer_token_indices(tokens)
                answer_logprobs = [
                    token_logprobs[idx]
                    for idx in answer_indices
                    if idx < len(token_logprobs)
                ]
            else:
                answer_logprobs = token_logprobs
                
            if answer_logprobs:
                conf = math.exp(float(np.mean(answer_logprobs)))
            else:
                conf = 0.0
            correct = int(pred_answer == gold_answer)
            confidences.append(conf)
            correctness.append(correct)
        except Exception as e:
            print(f"Error processing sample {i}: {str(e)}")
            confidences.append(0.0)
            correctness.append(0)
            pred_answers.append("")
        
    return confidences, correctness, pred_answers

