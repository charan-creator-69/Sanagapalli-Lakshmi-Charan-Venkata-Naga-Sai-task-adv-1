# Forest Fire Detection using CNN

An educational PyTorch binary image classifier: `0=no_fire`, `1=fire`. Supports image and video-file inference with OpenCV, an on-screen possible-fire warning after consecutive positive frames, and CSV frame logs. **Not an operational wildfire alarm, smoke detector, or a safety-clearance system.**

## Dataset

Ali Khan and Bilal Hassan, *Dataset for Forest Fire Detection* (2020), Mendeley Data v1, DOI 10.17632/gjmr63rz2r.1. [Source and download](https://data.mendeley.com/datasets/gjmr63rz2r/1). The source describes 1,900 RGB 250×250 images (950 each), CC BY 4.0. Download was unavailable in the build environment (DNS failure). No real dataset images are bundled. Download manually, unpack and arrange as below. Preserve attribution and follow source terms. Do not create artificial duplicates by merging multiple copies of the same split.

```
data/real/
  fire/          # positive images, subfolders allowed
  no_fire/       # negative images, subfolders allowed
  groups.csv     # optional; strongly recommended for video or event-based data
```

For independent event/video splits, supply `groups.csv` with columns `path,group`, paths relative to `data/real` (e.g. `fire/a.jpg,event_01`). Assign every image from the same event or recording to the same group; ensure at least five sufficiently diverse groups and both classes in each split. If group IDs are unavailable the code uses a stratified image-level 70/15/15 split; exact duplicate images are removed first, but near duplicates and event leakage remain possible. Group mode uses about 60/20/20 with five stratified group folds. For a formal published benchmark preserve its official test partition separately; this code makes a new coursework split. Inspect ambiguous labels, tiny images and difficult negatives (sunsets, fog, smoke, lights) before training. Genuine smoke-only events may be missed.

## Setup (Python 3.10 or 3.11)

```
python -m venv .venv
```
Windows PowerShell: `.venv\Scripts\Activate.ps1` (or use `.venv\Scripts\python.exe` directly). Linux/macOS: `source .venv/bin/activate`.

```
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```
For a CUDA GPU select the appropriate PyTorch installation from https://pytorch.org/get-started/locally/ before installing other dependencies. CPU is supported.

## Run notebook or CLI

```
jupyter notebook
```
Open `forest_fire_detection.ipynb`. The notebook defaults to a **synthetic demo** for immediate reproducibility. Change `DEMO = False` after downloading and organizing the genuine dataset. Run all cells and save. Alternatively:

```
python train_model.py --demo --epochs 4 --batch-size 16
python train_model.py --data data/real --output outputs/real --epochs 12 --batch-size 32
```

## Method

Validate readable images, remove exact decoded-pixel duplicates and conflicting labels, record cleaning counts, then stratify train/validation/test. Resize to 96×96, RGB conversion, scale to [0,1]. Apply training-only horizontal flips, small rotations and brightness/contrast adjustments. CNN: three convolution blocks (16, 32, 64 channels), batch normalization, ReLU, max pooling, adaptive pooling, dense 64, dropout 0.25, binary logit. Adam, weighted binary cross entropy, validation-loss early stopping, restore best checkpoint. Select F1-maximizing threshold on validation only and evaluate once on the held-out test. Scores are not calibrated probabilities.

## Image and video inference

```
python predict.py --model outputs/real/forest_fire_cnn.pt --image path/to/forest.jpg --output outputs/real/prediction.jpg
python predict.py --model outputs/real/forest_fire_cnn.pt --video path/to/clip.mp4 --output outputs/real/annotated.mp4 --consecutive 3
```
Demo versions: `python predict.py --model outputs/demo/forest_fire_cnn.pt --image data/demo/fire/010.png --output outputs/demo/annotated_demo.png` and use `--video outputs/demo/input_demo.mp4 --output outputs/demo/annotated_demo.mp4` instead of image arguments. Use only trusted checkpoints. All frames are processed; the file pipeline is not a guaranteed real-time system. Video warnings are visual only, not sent to emergency services. The CSV records scores, timestamps and warning flags; below-threshold is not proof of safety.

## Evaluation and results

`outputs/demo` is a reproducible software test using 160 **synthetic geometric patterns** after removing one duplicate and one corrupt file. Patterns are colored circles, not forest photographs or realistic simulated fires. Four CPU training epochs gave 100% accuracy, F1 1.0, ROC-AUC 1.0 on 24 held-out synthetic patterns. This reflects easy artificial color separation, **not real wildfire performance**. Image inference and a 15-frame synthetic video were also tested. Real-image metrics are pending. Seven generated charts, cleaning log, history, classification report, metrics, predictions, and checkpoint are saved. Use the real outputs for coursework. Report false negatives and false positives, recall, F1, ROC-AUC, and threshold tradeoffs. Test independent recordings and evaluate latency and scene diversity before considering operational use. Do not rely on this project for fire safety.

## GitHub submission

Create a new public repository `forest-fire-detection-cnn`. Do not upload datasets or images without the rights to distribute them. The gitignore excludes real dataset files, real checkpoints, individual prediction records and real videos. Inspect `git status` before pushing. Upload charts only if image rights allow; aggregate plots are preferable.

```
git init
git add .
git commit -m "Forest fire detection CNN project"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/forest-fire-detection-cnn.git
git push -u origin main
```
Replace YOUR_USERNAME. Submit the public link after verifying the notebook, genuine dataset results, and README. Update this README with the measured real-dataset results and limitations. No GitHub upload has been performed here.

## References
- https://data.mendeley.com/datasets/gjmr63rz2r/1
- https://docs.pytorch.org/tutorials/beginner/basics/intro.html
- https://docs.opencv.org/4.x/
- https://scikit-learn.org/stable/modules/model_evaluation.html
- https://docs.github.com/en/get-started
