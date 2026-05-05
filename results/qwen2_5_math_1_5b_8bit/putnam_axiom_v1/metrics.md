| Model                           | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| ------------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.1360   | 0.3377      | 0.4594 | 0.3409 | 0.2896 | -0.1385  |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.1360   | 0.3377      | 0.6151 | 0.3194 | 0.4266 | 0.2636   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.1360   | 0.3377      | 0.6266 | 0.3758 | 0.4196 | 0.2430   |
| Qwen/Qwen2.5-Math-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.1360   | 0.3377      | 0.5676 | 0.2698 | 0.3852 | 0.1423   |
