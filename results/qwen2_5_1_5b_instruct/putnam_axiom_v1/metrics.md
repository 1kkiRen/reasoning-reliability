| Model                      | Dataset         | QualityMetric | N   | Estimator                  | Accuracy | MeanQuality | AUROC  | ECE    | PRR    | PRR_norm |
| -------------------------- | --------------- | ------------- | --- | -------------------------- | -------- | ----------- | ------ | ------ | ------ | -------- |
| Qwen/Qwen2.5-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | Perplexity                 | 0.0766   | 0.2610      | 0.4303 | 0.3796 | 0.2050 | -0.1800  |
| Qwen/Qwen2.5-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | MaximumSequenceProbability | 0.0766   | 0.2610      | 0.5230 | 0.3526 | 0.2744 | 0.0465   |
| Qwen/Qwen2.5-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | AttentionScore (layer=0)   | 0.0766   | 0.2610      | 0.5968 | 0.5370 | 0.3046 | 0.1451   |
| Qwen/Qwen2.5-1.5B-Instruct | putnam_axiom_v1 | f1            | 522 | PTrue(final_answer)        | 0.0766   | 0.2610      | 0.4449 | 0.3258 | 0.2219 | -0.1248  |
