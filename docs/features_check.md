# Features check (step 10)

Sample: up to 200 random images each from train and valid, seed 0.
Pitch direction: pitch is NEGATIVE when the head is down (looking/nodding down) and POSITIVE when it tips up or back; baseline is about -1 for P and about +5 to +8 for J

## Per class
| cls | n | face_found_pct | EAR_median | MAR_median | PITCH_median | EAR_std | MAR_std | PITCH_std |
|---|---|---|---|---|---|---|---|---|
| awake | 172 | 87.2 | 0.285 | 0.011 | 9.28 | 0.085 | 0.107 | 8.251 |
| drowsy | 131 | 69.5 | 0.138 | 0.009 | -3.75 | 0.067 | 0.183 | 16.18 |

## Per split (augmented copies = file names containing `.rf.`)
| split | cls | n | augmented_copies | face_found_pct |
|---|---|---|---|---|
| train | awake | 113 | 113 | 87.6 |
| train | drowsy | 87 | 87 | 70.1 |
| valid | awake | 59 | 59 | 86.4 |
| valid | drowsy | 44 | 44 | 68.2 |

![boxplots](features_check.png)
## Verdict
- Do EAR / MAR / pitch separate `awake` from `drowsy`?
  MAR has weak/none separation while EAR and PITCH have clear seperation because:
    EAR: drowsy minus awake median = -0.147, effect size -1.99 
    MAR: drowsy minus awake median = -0.002, effect size +0.31
    PITCH: drowsy minus awake median = -13.030, effect size -1.27
- Face-found rate per class and what it means for fusion:
 Face found in only 69% of drowsy images: MediaPipe is blind when it is needed most.
 Face found is 87% of awake images: acceptable.
- Label noise suspected? If yes, revisit G1.
 no label noise suspect
- Runtime of features.py: 18.1 s for 303 images
