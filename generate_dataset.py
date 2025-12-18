import re
import json
import logging
from tqdm import tqdm
from datasets import load_dataset
from utils import *
from config import ExperimentConfig, ModelConfig, DatasetConfig, PromptConfig, DEFAULT_MODELS, DEFAULT_DATASETS, load_prompt_from_json

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)


def write_dataset_jsonl(path: str, data: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for item in data:
            json.dump(item, f, ensure_ascii=False)
            f.write("\n")

def collect_results_from_model(config: ExperimentConfig, questions: list, raw_gold_asnwers: list):
    """
    Receives experiment config, math problems and gold_answers from the dataset.
    Outputs model's confidences, predicted answers and correctness labels.
    
    Args:
        config: ExperimentConfig with model, prompt, and confidence_level settings
        questions: List of questions
        raw_gold_asnwers: List of raw gold answers
        
    Returns:
        List of result dictionaries
    """
    results = []
    for i in tqdm(range(len(questions)), desc="Generating answers"):
        try:
            gold_answer = str(extract_golden_answer(raw_gold_asnwers[i]))
            question = questions[i]
            final_prompt = construct_prompt(config.prompt.template, question)
            
            # Call API with model parameters
            response = prompt_api(
                final_prompt,
                model_name=config.model.name,
                base_url=config.model.base_url,
                max_tokens=config.model.max_tokens,
                temperature=config.model.temperature,
                top_p=config.model.top_p,
                use_chat=config.model.use_chat,
            )
            
            # Extract tokens and logprobs
            if "choices" in response and len(response["choices"]) > 0:
                choice = response["choices"][0]
                
                # Get text
                if "text" in choice:
                    text = choice["text"]
                elif "message" in choice:
                    text = choice["message"]["content"]
                else:
                    text = ""
                
                # Get logprobs
                tokens = []
                token_logprobs = []
                if "logprobs" in choice and choice["logprobs"]:
                    logprobs = choice["logprobs"]
                    if "tokens" in logprobs:
                        tokens = logprobs["tokens"]
                        token_logprobs = logprobs.get("token_logprobs", [])
                    elif "content" in logprobs:
                        content = logprobs["content"]
                        tokens = [item.get("token", "") for item in content]
                        token_logprobs = [item.get("logprob", 0.0) for item in content]
                
                if not tokens:
                    tokens = []
                    token_logprobs = []
            else:
                text = ""
                tokens = []
                token_logprobs = []
            
            pred_answer = str(extract_boxed_number(text))
            
            # Calculate confidence
            if config.confidence_level == "EM":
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
            
            results.append({
                "question": question,
                "raw_gold_answer": raw_gold_asnwers[i],
                "raw_pred_answer": text,
                "gold_answer": gold_answer,
                "pred_answer": pred_answer,
                "pred_tokens": tokens,
                "pred_logprobs": token_logprobs,
                "confidence": conf,
                "correctness": correct
            })
        except Exception as e:
            logging.error(f"Error processing sample {i}: {str(e)}")
            results.append({
                "question": questions[i] if i < len(questions) else "",
                "raw_gold_answer": raw_gold_asnwers[i] if i < len(raw_gold_asnwers) else "",
                "raw_pred_answer": "",
                "gold_answer": "",
                "pred_answer": "",
                "pred_tokens": [],
                "pred_logprobs": [],
                "confidence": 0.0,
                "correctness": 0,
                "error": str(e)
            })
        
    return results

def main():
    # Load configuration
    model = DEFAULT_MODELS["qwen-1.5b"]
    dataset = DEFAULT_DATASETS["gsm8k"]
    prompt_template = load_prompt_from_json("prompt.json", "Qwen_prompt")
    if not prompt_template:
        logging.warning("No prompt loaded from prompt.json, using default.")
        prompt_template = "You are an expert mathematitian. Solve the following math problem step by step. Conclude the answer by putting your final answer within \\boxed\\.\n\nProblem: {question}"
    
    prompt = PromptConfig(name="qwen_math", template=prompt_template)
    config = ExperimentConfig(
        model=model,
        dataset=dataset,
        prompt=prompt,
        confidence_level="seq",
        n_samples=None,  # Use all samples
    )
    
    # Load dataset
    ds = load_dataset(dataset.hf_path, dataset.hf_config)
    df = ds[dataset.split].to_pandas()
    questions, answers = collect_qa_from_dataset(df, n_problems=len(df))
    logging.info(f"Starting dataset generation for test split of length {len(df)}")
    
    # Generate results
    results = collect_results_from_model(config, questions, answers)
    
    # Save results
    model_name = model.name.replace("/", "_").replace("-", "_")
    output_path = f"generated_answers_{model_name}.jsonl"
    logging.info(f"Saving {len(results)} samples to {output_path}")
    write_dataset_jsonl(output_path, results)


if __name__ == "__main__":
    main()

    