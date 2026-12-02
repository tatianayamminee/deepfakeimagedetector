# Runs tested on data_video

'Feed accuracy' = test accuracy after feed (half size + JPEG 50). 'Clip accuracy' = whole video clips, frame scores averaged. 'Over seeds' = mean ± standard deviation of the accuracy when the run is repeated with other random seeds.

| Run | Trained on | Backbone | Augmentation | Accuracy | Over seeds | AUC | Clip accuracy | Feed accuracy | Params (M) | GFLOPs | CPU ms/img | Train min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| detector_on_data_video | data | mobilenet_v3_large | yes | 76.88% | - | 0.8385 | 78.65% | 65.62% | 2.98 | 0.21 | 40.9 | nan |
| video_detector | data_video+data | mobilenet_v3_large | yes | 90.12% | - | 0.9722 | 91.06% | 86.10% | 2.98 | 0.21 | 39.8 | 18.4 |
| video_detector_v2 | data_video+data_video_new+data | mobilenet_v3_large | yes | 89.62% | - | 0.9651 | 90.67% | 74.46% | 2.99 | 0.21 | 41.6 | 19.1 |
| video_only | data_video | mobilenet_v3_large | yes | 87.06% | - | 0.9569 | 87.79% | 84.31% | 2.98 | 0.21 | 40.0 | 10.9 |
