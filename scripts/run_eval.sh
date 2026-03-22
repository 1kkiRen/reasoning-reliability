# Run from the workspace root:  bash scripts/run_eval.sh

# base
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_1_5b --dataset gsm8k --quality-metric bertscore --collect-attention --output results/qwen2_5_math_1_5b_gsm8k.txt --batch-size 80 --ue-estimators perplexity,maxprob,p_true
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_1_5b --dataset math500 --quality-metric bertscore --collect-attention --output results/qwen2_5_math_1_5b_math500.txt --batch-size 16 --ue-estimators perplexity,maxprob,p_true
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_7b --dataset gsm8k --quality-metric bertscore --collect-attention --output results/qwen2_5_math_7b_gsm8k.txt --batch-size 64 --ue-estimators perplexity,maxprob,p_true
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_7b --dataset math500 --quality-metric bertscore --collect-attention --output results/qwen2_5_math_7b_math500.txt --batch-size 14 --ue-estimators perplexity,maxprob,p_true

# 4bit
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_1_5b_4bit --dataset gsm8k --quality-metric bertscore --collect-attention --output results/qwen2_5_math_1_5b_4bit_gsm8k.txt --batch-size 80 --ue-estimators perplexity,maxprob,p_true
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_1_5b_4bit --dataset math500 --quality-metric bertscore --collect-attention --output results/qwen2_5_math_1_5b_4bit_math500.txt --batch-size 22 --ue-estimators perplexity,maxprob,p_true
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_7b_4bit --dataset gsm8k --quality-metric bertscore --collect-attention --output results/qwen2_5_math_7b_4bit_gsm8k.txt --batch-size 64 --ue-estimators perplexity,maxprob,p_true
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_7b_4bit --dataset math500 --quality-metric bertscore --collect-attention --output results/qwen2_5_math_7b_4bit_math500.txt --batch-size 14 --ue-estimators perplexity,maxprob,p_true

# 8bit
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_1_5b_8bit --dataset gsm8k --quality-metric bertscore --collect-attention --output results/qwen2_5_math_1_5b_8bit_gsm8k.txt --batch-size 80 --ue-estimators perplexity,maxprob,p_true
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_1_5b_8bit --dataset math500 --quality-metric bertscore --collect-attention --output results/qwen2_5_math_1_5b_8bit_math500.txt --batch-size 22 --ue-estimators perplexity,maxprob,p_true
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_7b_8bit --dataset gsm8k --quality-metric bertscore --collect-attention --output results/qwen2_5_math_7b_8bit_gsm8k.txt --batch-size 64 --ue-estimators perplexity,maxprob,p_true
CUDA_VISIBLE_DEVICES=0,1 python run_and_evaluate.py --model-config qwen2_5_math_7b_8bit --dataset math500 --quality-metric bertscore --collect-attention --output results/qwen2_5_math_7b_8bit_math500.txt --batch-size 14 --ue-estimators perplexity,maxprob,p_true