| Model                         | Dataset     | QualityMetric | N    | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ----------- | ------------- | ---- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | Perplexity                 | 0.1430   | 0.3298      | 0.6753 | 0.6409 | 0.4682 | 0.4034   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | MaximumSequenceProbability | 0.1430   | 0.3298      | 0.6801 | 0.6475 | 0.4704 | 0.4098   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | AttentionScore (layer=0)   | 0.1430   | 0.3298      | 0.6039 | 0.3004 | 0.3950 | 0.1902   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_omnimath | f1            | 1000 | PTrue(final_answer)        | 0.1430   | 0.3298      | 0.5887 | 0.3354 | 0.3604 | 0.0897   |
