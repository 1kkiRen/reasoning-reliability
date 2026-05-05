| Model                           | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.1571   | 0.3370      | 0.4414 | 0.2825 | 0.2591 | -0.2276  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.1571   | 0.3370      | 0.5762 | 0.2127 | 0.3802 | 0.1259   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.1571   | 0.3370      | 0.6049 | 0.4248 | 0.3896 | 0.1535   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.1571   | 0.3370      | 0.6101 | 0.2543 | 0.4015 | 0.1881   |
