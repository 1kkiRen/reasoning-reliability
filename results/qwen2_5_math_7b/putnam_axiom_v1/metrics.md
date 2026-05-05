| Model                         | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.2146   | 0.4524      | 0.5929 | 0.4952 | 0.5140 | 0.1857   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.2146   | 0.4524      | 0.6092 | 0.5002 | 0.5419 | 0.2686   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.2146   | 0.4524      | 0.5955 | 0.1866 | 0.5075 | 0.1662   |
| Qwen/Qwen2.5-Math-7B-Instruct | putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.2146   | 0.4524      | 0.5977 | 0.1544 | 0.4822 | 0.0910   |
