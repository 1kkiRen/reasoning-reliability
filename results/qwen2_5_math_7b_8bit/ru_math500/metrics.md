| Model                         | Dataset    | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ---------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | Perplexity                 | 0.6940   | 0.8180      | 0.6297 | 0.1559 | 0.8619 | 0.2704   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | MaximumSequenceProbability | 0.6940   | 0.8180      | 0.7010 | 0.1634 | 0.8959 | 0.4788   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | AttentionScore (layer=0)   | 0.6940   | 0.8180      | 0.6845 | 0.0844 | 0.8951 | 0.4739   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_math500 | f1            | 500 | PTrue(final_answer)        | 0.6940   | 0.8180      | 0.5980 | 0.2231 | 0.8431 | 0.1548   |
