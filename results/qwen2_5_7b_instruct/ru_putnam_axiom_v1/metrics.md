| Model                    | Dataset            | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------ | ------------------ | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.1418   | 0.3623      | 0.5209 | 0.2808 | 0.3428 | -0.0563  |
| Qwen/Qwen2.5-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.1418   | 0.3623      | 0.6026 | 0.3572 | 0.4305 | 0.2071   |
| Qwen/Qwen2.5-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.1418   | 0.3623      | 0.5871 | 0.4016 | 0.4442 | 0.2481   |
| Qwen/Qwen2.5-7B-Instruct | ru_putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.1418   | 0.3623      | 0.5398 | 0.2304 | 0.3756 | 0.0424   |
