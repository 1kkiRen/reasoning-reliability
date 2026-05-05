| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.8961   | 0.8971      | 0.6701 | 0.0911 | 0.9305 | 0.3457   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.8961   | 0.8971      | 0.7741 | 0.0938 | 0.9591 | 0.6383   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.8961   | 0.8971      | 0.7479 | 0.3474 | 0.9483 | 0.5279   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.8961   | 0.8971      | 0.7037 | 0.2998 | 0.9322 | 0.3636   |
