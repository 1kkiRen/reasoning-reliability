| Model                         | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ----------------------------- | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | Perplexity                 | 0.2146   | 0.4308      | 0.5955 | 0.5269 | 0.4904 | 0.1764   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | MaximumSequenceProbability | 0.2146   | 0.4308      | 0.5995 | 0.5336 | 0.5009 | 0.2070   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | AttentionScore (layer=0)   | 0.2146   | 0.4308      | 0.5774 | 0.2305 | 0.4681 | 0.1113   |
| Qwen/Qwen2.5-Math-7B-Instruct | ru_putnam_axiom_v2 | f1            | 522 | PTrue(final_answer)        | 0.2146   | 0.4308      | 0.5312 | 0.2578 | 0.4359 | 0.0169   |
