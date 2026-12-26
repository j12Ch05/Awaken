# N.B
- EAR= Ear Aspect Ratio | MAR= Mouth Aspect Ratio
- pitch negative= head is down

  - J make sure to set the nod rule as pitch below baseline by 15 to 20°
  - P's pitch sits near -1° while J's near +5 to +8
- ## Error Analysis

  ### Result

  Valid errors: 7 (6 drowsy predicted as awake, 1 awake predicted as drowsy, from the confusion matrix).
  Train errors: 10. Total listed: 17.
  Cause tags: label 17, data 0, model 0.### Three bullets with actions


  - **Labels (17 of 17 errors):** the model disagrees with the label even on
    images it trained on, which is the usual sign of label noise rather than
    model weakness.
    - Action: send the list to J to relabel or remove in a NEW version
      (dataset_v2). Never edit the frozen dataset_v1. Then retrain and
      compare on valid. Valid drowsy recall (0.864) is likely understated by
      these labels.
  - **Data (0 errors):** no error was caused by lighting, angle or glasses. That
    does not show the data is representative, because errors on a single-person
    or near-duplicate set cannot reveal it.
    - Action: keep step 20 (fine-tune and
      test on P and J frames) as the real check.
  - **Model (0 errors):** no sign the model is the limit.
    - Action: postpone
      step 18 experiments (imgsz, augmentation) until the labels are fixed,
      otherwise we tune to noise. Fusion (step 26) stays as planned.

## The 4 variants

- e1_imgsz960: looks at bigger pictures. The images are shrunk to 960 instead of 640 pixels. Faces are small in your photos, so more detail might help. It got worse (0.807), so drop it.
- e2_aug_strong: more random changes. Stronger colour changes, rotation and zoom. This tries to make the model cope with other lighting and angles. The result was about the same as v1.
- e3_aug_light: fewer random changes. No mosaic, less zoom. The model studies nearly the same pictures every time. It scores a bit higher on valid. But your valid images are nearly copies of the training images, so a model that memorizes looks better there.
- e4_freeze10: freeze part of the model. The first 10 layers keep what they already learned from the big pre-training and are not changed. Only the later layers learn from your images. With a small dataset this can help avoid overfitting. The result was about the same as v1.


## After the review in step 20

### Reviewing the CSVs (with vs without numbers)

#### j_vid_day_light_predictions

irst 20:
|KEY|Confidence||
|-|-|-  
|key ('545',)            |     conf    |       A='0.579'  B='0.601'|
  |key ('560',)            |     conf       |    A='0.578'  B='0.554'|
  |key ('1409',)          |      conf    |       A='0.683'  B='0.655'|
  |key ('1410',)          |      conf     |      A='0.757'  B='0.735'|
  |key ('1411',)          |      conf    |       A='0.589'  B='0.564'|
  |key ('1550',)          |      conf      |     A='0.744'  B='0.708'|
  |key ('1624',)          |      conf    |       A='0.5'  B='0.533'|
  |key ('1627',)          |      conf      |     A='0.653'  B='0.633'|
  |key ('1629',)          |      conf         |  A='0.691'  B='0.726'|
  |key ('1635',)          |      conf     |      A='0.699'  B='0.73'|
  |key ('1636',)          |      conf     |      A='0.679'  B='0.711'|
  |key ('1655',)          |      conf     |      A='0.533'  B='0.567'|
  |key ('1656',)          |      conf     |      A='0.484'  B='0.505'|
  |key ('1657',)          |      conf     |      A='0.507'  B='0.572'|
  |key ('1660',)          |      conf     |      A='0.313'  B='0.36'|
  |key ('1664',)          |      conf     |      A='0.402'  B='0.477'|
  |key ('1665',)          |      conf     |      A='0.49'  B='0.539'|
  |key ('1667',)          |      conf     |      A='0.655'  B='0.703'|
  |key ('1668',)          |      conf     |      A='0.387'  B='0.418'|
  |key ('1670',)          |      conf     |      A='0.454'  B='0.478' |

#### p_vid_predictions 
IDENTICAL

#### j_vid_in_the_dark_predictions
IDENTICAL

#### j_vid_day_light_w_sun_glasses_prediction
IDENTICAL

#### j_vid_in_the_dark_w_sun_glasses_predictions
IDENTICAL