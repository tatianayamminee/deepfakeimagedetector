# Runs tested on data

'Feed accuracy' = test accuracy after feed (half size + JPEG 50). 'Clip accuracy' = whole video clips, frame scores averaged. 'Over seeds' = mean ± standard deviation of the accuracy when the run is repeated with other random seeds.

| Run | Trained on | Backbone | Augmentation | Accuracy | Over seeds | AUC | Clip accuracy | Feed accuracy | Params (M) | GFLOPs | CPU ms/img | Train min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| detector | data | mobilenet_v3_large | yes | 95.90% | 95.83% ± 0.40% (3 runs) | 0.9918 | - | 87.20% | 2.98 | 0.21 | 42.8 | 12.3 |
| detector_v2 | data+data_flux | mobilenet_v3_large | yes | 96.00% | - | 0.9945 | - | 91.35% | 2.98 | 0.21 | 41.2 | 6.8 |
| dinov2_small | data | dinov2_small | yes | 97.25% | - | 0.9966 | - | 87.45% | 21.63 | 5.51 | 23.4 | 80.5 |
| image_ensemble | data | ensemble of detector + mobilenet_v3_small + resnet50 | yes | 97.00% | - | 0.9955 | - | 88.25% | 27.43 | 4.36 | 84.1 | nan |
| image_ensemble_v2 | data | vote of mobilenet_v3_large + dinov2_small | yes | 97.90% | - | 0.9969 | - | 88.55% | 24.61 | 5.73 | 56.9 | nan |
| mobilenet_v3_small | data | mobilenet_v3_small | yes | 95.10% | 94.65% ± 0.58% (3 runs) | 0.9906 | - | 85.40% | 0.93 | 0.05 | 28.7 | 6.1 |
| no_aug | data | mobilenet_v3_large | no | 97.80% | - | 0.9976 | - | 81.85% | 2.98 | 0.21 | 39.5 | 13.2 |
| resnet50 | data | resnet50 | yes | 94.30% | - | 0.9884 | - | 86.65% | 23.52 | 4.09 | 13.6 | 61.1 |
