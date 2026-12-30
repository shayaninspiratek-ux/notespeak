# NoteSpeak

A Pakistani currency note reader for blind and low-vision people. Show a note to the camera and it
says the value, in English or Urdu. If it is not confident it says "Not sure" instead of guessing.

The model runs inside the web browser. Photos never leave the device, and no server or API is needed.

## Use it
- **On your computer:** double-click `run.bat` (or `pip install -r requirements.txt`, then `python app.py`).
- **On the web:** publish the `docs` folder with GitHub Pages (see `GITHUB_GUIDE.md`). It then works on
  phones, tablets and computers from one link.

Press **Start reading**, allow the camera, and hold one note inside the corners.

| Key | Action |
|---|---|
| S | start or stop reading |
| Space | read once |
| A / U | add the note to the total / undo |
| T | say the total |
| P | presentation view (for a projector) |

**Many notes:** choose "Count many notes" and show them one at a time. Each note is added to the total
when it is recognised; take it away before showing the next.

## How it works
1. The browser takes the centre square of the camera frame.
2. `docs/find-note.js` finds the note with classic image processing (Lab colour distance from the
   border, morphology, largest blob) and crops around it.
3. A MobileNetV2 model (transfer learning, ONNX format) gives a probability for 15 classes:
   7 notes, front and back, plus "none" for pictures with no note. Front and back of a note are added together.
4. Below the confidence threshold the answer is "Not sure".
5. In live reading, a value is spoken only after three matching reads in a row.

## Results
See `results/RESULTS.md`. On table photos from sessions never seen in training the model reads 90.0% of notes
correctly; on generated busy-background pictures 76.7%, and on generated folded or crumpled notes 61.1%
(the earlier model: 37.9% and 19.4%). At the app's threshold, 99.1% of spoken values on table photos are
correct. The classic baseline (ORB + Bag of Visual Words + SVM) reads 20.2% of notes.

## Folders
- `docs/`        the app: page, styles, scripts, fonts, the model and the in-browser runtime
- `app.py`       small local server (serves `docs/` and saves your own training photos)
- `training/`    scripts that produced the model and the results
- `results/`     results table, confusion matrix, comparison chart
- `NoteSpeak_Training.ipynb`   the same training for Google Colab
- `CREDITS.md`   dataset, model, font and library sources

## Limits
- It reads the value only. It cannot tell a real note from a fake one.
- It knows the current note designs and must be retrained when new designs arrive.
- One note at a time. The Rs 75 commemorative note is not included.
- The "no note" class was trained on table backgrounds and everyday pictures, not on your room. Save some
  photos under the label "No note" in the local app and retrain if an empty view is ever read as a note.
- Training photos were phone shots of notes on tables. Add your own webcam photos
  ("Save my own training photos" in the local app) and retrain for the best live results.
