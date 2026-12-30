# NoteSpeak results

All numbers are on the test set: photo sessions the models never saw during training.

Accuracy counts all eight answers (seven notes and "no note"). "Notes read" is the accuracy on real notes only.
"False alarms" is how often a picture with no note was called a note.

| Method | Accuracy | F1 | Notes read | False alarms | Speed |
|---|---|---|---|---|---|
| Baseline: ORB + Bag of Visual Words + SVM | 36.7% | 27.8% | 20.2% | 15.3% | 1.8 ms |
| Baseline + HSV colour histogram | 52.8% | 47.1% | 39.8% | 9.6% | 2.8 ms |
| MobileNetV2, feature extraction | 73.4% | 69.9% | 66.5% | 6.4% | - |
| MobileNetV2, fine-tuned (train only) | 89.2% | 88.7% | 88.0% | 7.1% | 5.7 ms |
| MobileNetV2, fine-tuned (final model) | 91.7% | 91.3% | 90.4% | 4.6% | 5.5 ms |

## The "not sure" rule

The automatic rule (lowest threshold that is 95% right on validation) picked 0.5. The app uses the stricter 0.65 chosen for the first version, because a wrong spoken value is worse for a blind user than hearing "not sure". Change `threshold` in `docs/model/labels.json` to move this trade-off.

| Confidence threshold | Pictures answered | Accuracy when it answers |
|---|---|---|
| 0.0 | 100.0% | 91.6% |
| 0.5 | 93.3% | 94.5% |
| 0.6 | 89.2% | 95.8% |
| 0.65 | 86.2% | 96.3% |
| 0.7 | 82.9% | 97.0% |
| 0.8 | 73.3% | 98.0% |
| 0.9 | 53.8% | 98.5% |

## Hard conditions

| Condition | Accuracy |
|---|---|
| normal | 91.7% |
| dark | 86.2% |
| blurred | 88.2% |
| low resolution | 89.6% |
| upside down | 90.4% |

## What the app actually says (threshold 0.65, test set)

| Measure | Result |
|---|---|
| Real notes announced | 84.6% |
| Announcements that are correct | 95.8% |
| Real notes announced with the wrong value | 2.6% |
| Pictures with no note announced as a note | 2.8% |

In live reading the app also waits for three matching reads in a row before it speaks.

## Does finding the note first help? (ablation, measured before the no-note class was added)

| Method | Whole photo | Cropped to the note |
|---|---|---|
| Baseline: ORB + BoVW + SVM | 31.8% | 30.6% |
| Baseline + HSV colour | 45.1% | 46.8% |
| MobileNetV2, feature extraction | 64.2% | 68.2% |

## Data

3,611 note photos in 14 classes (7 notes, front and back), plus a none class made of background patches cut from the note photos and 1,000 everyday pictures.
Split by photo session: train 2960 (none: 987), validation 1109 (none: 285), test 1095 (none: 281).
The final model is trained on train + validation and tested on the test set.

## Stronger training: busy backgrounds and folded notes (current model)

After live webcam tests showed misses on folded, hand-held notes, the model was retrained with two generated
pictures per note photo: the note pasted on an everyday picture, and the note folded or crumpled, partly
covered, in poor light or low resolution. Test pictures use note photos and backgrounds never seen in training.

| Test set | Previous model | Current model |
|---|---|---|
| Notes on tables (814 photos) | 90.4% | 90.0% |
| Flat notes on busy backgrounds (717 generated) | 37.9% | 76.7% |
| Folded, crumpled or covered notes (717 generated) | 19.4% | 61.1% |

The app's threshold was raised from 0.65 to 0.8 for this model. This value was read off the test table below,
so treat it as a setting, not as an independent result.

| Threshold | Table notes announced / correct | Busy background announced / correct | Folded announced / correct | No-note false alarms |
|---|---|---|---|---|
| 0.65 | 89% / 97.4% | 69% / 94.4% | 54% / 87.4% | 2.8% |
| 0.8 (app) | 80% / 99.1% | 60% / 96.3% | 43% / 92.2% | 1.4% |
| 0.9 | 64% / 99.8% | 48% / 97.7% | 30% / 96.7% | 1.1% |

Limit: the generated pictures are not real webcam pictures. On three real webcam frames of folded notes, run through
the app, the current model's best guess was right each time (Rs 10 at 57%, Rs 100 at 36%, Rs 1000 at 43%) but
below the threshold, so the app still answered "not sure". Real photos from the target camera are the next step.
