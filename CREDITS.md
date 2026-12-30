# Credits and sources

State these in your report and presentation.

## Dataset
- **Pakistani currency classification dataset** by GitHub user *waleedsid*
  https://github.com/waleedsid/Pakistani-currency-classification
- 3,611 phone photos of the seven Pakistani notes (Rs 10, 20, 50, 100, 500, 1000, 5000), front and back,
  on about ten different backgrounds, including folded notes and hands.
- The repository has no licence file. It is used here for a course project with credit. Ask the author
  before any public or commercial use, and do not re-upload the photos.
- NoteSpeak does not use that repository's code. Only the photos are used.

## "Not a note" pictures
- 1,000 everyday pictures (one per ImageNet category) from https://github.com/EliSchwartz/imagenet-sample-images
- Used only during training as examples of things that are not notes. They are not included in this project.

## Pre-trained model
- **MobileNetV2** pre-trained on ImageNet, from the *timm* library by Ross Wightman (Apache 2.0 licence)
  https://github.com/huggingface/pytorch-image-models
- NoteSpeak replaces the last layer and fine-tunes the network on the currency photos (transfer learning).

## Libraries and fonts
- OpenCV, PyTorch, timm, scikit-learn, FastAPI.
- ONNX Runtime Web by Microsoft (MIT licence), in `docs/ort/`, runs the model in the browser.
- Fonts in `docs/fonts/`: Zilla Slab by Mozilla and Atkinson Hyperlegible by the Braille Institute (both SIL Open Font License).

## What is new in NoteSpeak
- A leak-safe split: whole photo sessions are kept together, so test photos come from unseen backgrounds.
- A note-finding step (classic image processing) before the model.
- A baseline (ORB + Bag of Visual Words + SVM) compared with transfer learning.
- A "no note" class, a "not sure" rule, and a test under hard conditions.
- The app, its design, the spoken output and the running total.
