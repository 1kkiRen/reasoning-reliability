| Model                         | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.9075   | 0.9081      | 0.6421 | 0.0832 | 0.9290 | 0.2446   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.9075   | 0.9081      | 0.7604 | 0.0852 | 0.9584 | 0.5779   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.9075   | 0.9081      | 0.7549 | 0.3898 | 0.9490 | 0.4719   |
| Qwen/Qwen2.5-Math-7B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.9075   | 0.9081      | 0.7237 | 0.3161 | 0.9442 | 0.4166   |
