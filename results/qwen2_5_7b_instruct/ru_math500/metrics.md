| Model                    | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.2860   | 0.4472      | 0.5525 | 0.2434 | 0.4387 | -0.0200  |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.2860   | 0.4472      | 0.6404 | 0.2659 | 0.5391 | 0.2637   |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.2860   | 0.4472      | 0.6359 | 0.3285 | 0.5208 | 0.2119   |
| Qwen/Qwen2.5-7B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.2860   | 0.4472      | 0.6062 | 0.1503 | 0.5084 | 0.1768   |
