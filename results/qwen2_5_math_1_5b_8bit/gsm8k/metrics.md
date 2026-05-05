| Model                           | Dataset | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | ------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | Perplexity                 | 0.2957   | 0.2978      | 0.6867 | 0.4401 | 0.4337 | 0.3768   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | MaximumSequenceProbability | 0.2957   | 0.2978      | 0.7237 | 0.4748 | 0.4541 | 0.4335   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | AttentionScore (layer=0)   | 0.2957   | 0.2978      | 0.6795 | 0.3653 | 0.4055 | 0.2986   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | gsm8k   | f1            | 1319 | PTrue(final_answer)        | 0.2957   | 0.2978      | 0.4533 | 0.3117 | 0.2631 | -0.0966  |
