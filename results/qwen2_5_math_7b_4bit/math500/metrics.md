| Model                         | Dataset | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | Perplexity                 | 0.6820   | 0.8016      | 0.7489 | 0.1738 | 0.8918 | 0.5149   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | MaximumSequenceProbability | 0.6820   | 0.8016      | 0.8115 | 0.1774 | 0.9241 | 0.6977   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | AttentionScore (layer=0)   | 0.6820   | 0.8016      | 0.7689 | 0.0505 | 0.9097 | 0.6162   |
| Qwen/Qwen2.5-Math-7B-Instruct | math500 | f1            | 500 | PTrue(final_answer)        | 0.6820   | 0.8016      | 0.5230 | 0.2064 | 0.8129 | 0.0688   |
