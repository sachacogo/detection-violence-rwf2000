# Violence detection in videos (RWF-2000)

Classifying video clips as "violence" / "non-violence" with **3D convolutional networks** that
combine RGB frames and **optical flow**, trained on a **small dataset**: 200 videos instead of the
2,000 of RWF-2000.

**Individual** computer vision project, carried out during my exchange semester at
**Hanyang University** (Seoul), 2026.

## What I did

- **Designed and coded six 3D CNN architectures from scratch** in PyTorch, without reusing any
  public implementation or pre-trained model.
- **Built the whole pipeline**: video preprocessing with optical flow, training, model selection,
  testing, then a demo on a real-world video.
- **Reached 0.87 AUROC and 80 % accuracy** with a model of only 92,000 parameters, 4 times lighter
  than the reference approach, on a dataset of only 200 videos.
- **Set up a rigorous evaluation**: selection on the validation set only, averaging of 3
  checkpoints, test set evaluated once.

**Skills**: Python · PyTorch · 3D CNN · optical flow (Farneback) · OpenCV · scikit-learn · model
evaluation (AUROC)

[![Demo: probability of violence over a surveillance video (blurred frames, click to see the original)](docs/demo_floutee.png)](docs/demo_originale.png)

*The model applied to an unseen video, with 5 s sliding windows. The frames are blurred on purpose:
**click the image to see the original**.*

## Results

Six architectures trained under the same conditions (30 epochs, fixed seed). For each one, the 3
best checkpoints are picked **on the validation set only**, then their predictions are averaged and
evaluated once on the test set.

| Model | Parameters | Test AUROC | Test accuracy |
|---|---:|---:|---:|
| **FlowGatedLiteBN** | 92,530 | **0.87** | **80 %** |
| FusionModel | 409,570 | 0.84 | 80 % |
| MyFusionModelV5 | 19,210 | 0.70 | 70 % |
| MyFusionModelV2 | 357,762 | 0.70 | 60 % |
| ThreeBranchModel | 83,106 | 0.68 | 70 % |
| MyFusionModel | 73,835 | 0.57 | 60 % |

The test set has only **20 videos**: 80 % means 16 correct answers, and a 5-point gap is a single
video. These figures give an order of magnitude, not a fine ranking.

**Takeaways**
- The best model is also one of the lightest: with 160 training videos, a network 4 times smaller
  than FusionModel does at least as well.
- Validation-based selection can be misleading: ThreeBranchModel reached 0.92 AUROC on validation
  (40 videos) but only 0.68 on test. Hence the choice to average 3 checkpoints instead of keeping
  only the best one.

Per-checkpoint details: [`experiences/resultats_test_top3.csv`](experiences/resultats_test_top3.csv).
Training curves: `experiences/<model>/log.txt`.

## Method

**Preprocessing** (`01_pretraitement_et_entrainement.ipynb`)
- Each video is resized to 224 × 224.
- Dense optical flow is computed with the **Farneback** method between consecutive frames.
- RGB (3 channels) and flow (2 channels) are stacked into a 5-channel tensor, saved as `.npy`.
- During training: 64 frames sampled uniformly, random flip.

**Architectures**
- **FusionModel**: my first architecture, built from the principle described in the RWF-2000 paper
  (without reusing its code). An RGB branch and an optical flow branch made of 3D convolutions; the
  output of the flow branch multiplies the RGB branch and acts as a "gate" that lets moving regions
  through.
- **FlowGatedLiteBN**: lightweight version. The 3D convolutions are factorised (spatial then
  temporal, P3D style) and followed by batch normalisation: 4.4 times fewer parameters.
- **ThreeBranchModel**: same principle, with separate branches for horizontal and vertical flow.
- **MyFusionModel, V2, V5**: other explored variants, more or less deep (19,210 parameters for V5).

**Demo on any video** (`03_demo_sur_video.ipynb`): same preprocessing as in training, applied over
5 s sliding windows. The notebook produces the probability curve, an annotated video and animated
bars.

My from-scratch Lucas-Kanade optical flow is in another repository:
[computer-vision-playground](https://github.com/sachacogo/computer-vision-playground/blob/main/vision-from-scratch/LucasKanade_FromScratch.py).

## Usage

```bash
pip install -r requirements.txt
```

1. Download [RWF-2000](https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection)
   and put a subset in `data/RWF-2000/{train,val,test}/{Fight,NonFight}/`.
   Here: 80 + 80 training videos, 20 + 20 validation, 10 + 10 test.
2. `01_pretraitement_et_entrainement.ipynb`: conversion to `.npy`, then training.
3. `02_selection_et_test.ipynb`: checkpoint selection on validation, then test.
4. `03_demo_sur_video.ipynb`: analysis of any video. The weights of the best model are included:
   `experiences/FlowGatedLiteBN/checkpoint_epoch23.pth`.

Weights & Biases tracking is optional.

## Limitations

- 200 videos in total: results vary noticeably from one checkpoint to another.
- RWF-2000 comes from surveillance cameras; performance on other kinds of video was not evaluated.
- Such a system should never be used alone to make a decision about a person.

## Credits

- Dataset: M. Cheng, K. Cai, M. Li, *RWF-2000: An Open Large Scale Video Database for Violence
  Detection*, ICPR 2020. The videos are not redistributed here.
- Demo: video from UCF-Crime (W. Sultani, C. Chen, M. Shah, *Real-world Anomaly Detection in
  Surveillance Videos*, CVPR 2018).
- Models, training, selection and evaluation: my own work. Only the starting template of the
  notebooks (data loading) was provided by the course (Heejoon Moon).

## License

The code is released under the MIT licence, see [`LICENSE`](LICENSE). The provided weights were
trained on RWF-2000 and are subject to the dataset's terms of use (research only).
