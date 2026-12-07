<h1 align="center">Label-Efficient Vision</h1>

<p align="center">
  <b>How many labelled images does an image classifier need? Frozen DINOv2 features against a ResNet trained from scratch on CIFAR-10, from one to 4,500 labels per class</b>
</p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-timm-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="DINOv2" src="https://img.shields.io/badge/DINOv2-ViT--S%2F14-0467DF">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-probes-F7931E?logo=scikitlearn&logoColor=white">
  <img alt="tests" src="https://github.com/Profesor47/label-efficient-vision/actions/workflows/tests.yml/badge.svg">
</p>

---

Labelling is usually the most expensive part of a vision project. This study measures how much of that cost a self-supervised backbone removes. DINOv2 ViT-S/14 (Oquab et al., 2023) was trained on 142 million images without labels; here it is frozen, every CIFAR-10 image is embedded once, and only a small classifier is fitted on top. The comparison is a ResNet trained from scratch on exactly the same labelled images, together with a k-nearest-neighbour classifier on raw pixels as a floor.

| Labelled images per class | Frozen DINOv2 + linear probe | ResNet trained from scratch |
|---|---|---|
| 1 | **60.0 %** | (not trained) |
| 10 | **90.7 %** | 26.3 % |
| 100 | **94.6 %** | 54.8 % |
| 250 | **95.2 %** | 68.0 % |

With **one labelled image per class**, the probe on frozen DINOv2 features is already more accurate than the ResNet trained on **100 per class**, and with ten per class it passes 90 %. At every budget up to 250 per class, the ResNet stays at least 27 points below the probe.

<p align="center"><img src="assets/data_efficiency.png" width="85%" alt="Test accuracy against the number of labelled images per class"></p>

## Results

CIFAR-10 test accuracy (10,000 images) in percent, as mean ± standard deviation over three random labelled subsets. Each subset has exactly the stated number of images per class. Values without a standard deviation are single runs: all methods at 4,500 per class, where the subset is the whole pool, and the ResNet from 25 per class upwards.

| Labels per class | Labelled images | DINOv2 + linear probe | DINOv2 + k-NN | ResNet from scratch | Pixels + k-NN |
|---|---|---|---|---|---|
| 1 | 10 | **60.0 ± 6.4** | 61.6 ± 6.7 | - | 16.5 ± 1.2 |
| 2 | 20 | **76.9 ± 2.3** | 75.6 ± 3.5 | - | 15.1 ± 2.7 |
| 5 | 50 | **86.9 ± 2.2** | 84.4 ± 1.6 | 23.2 ± 0.7 | 17.5 ± 1.1 |
| 10 | 100 | **90.7 ± 0.2** | 87.8 ± 0.4 | 26.3 ± 0.3 | 18.4 ± 1.8 |
| 25 | 250 | **93.3 ± 0.2** | 91.1 ± 0.5 | 36.1 | 20.5 ± 1.9 |
| 50 | 500 | **93.8 ± 0.3** | 91.8 ± 0.4 | 45.2 | 23.2 ± 0.2 |
| 100 | 1,000 | **94.6 ± 0.2** | 92.9 ± 0.4 | 54.8 | 25.9 ± 1.0 |
| 250 | 2,500 | **95.2 ± 0.0** | 94.2 ± 0.1 | 68.0 | 28.1 ± 0.3 |
| 500 | 5,000 | **95.7 ± 0.1** | 94.8 ± 0.0 | - | 29.6 ± 0.3 |
| 1,000 | 10,000 | **96.0 ± 0.1** | 95.2 ± 0.1 | - | 31.7 ± 0.6 |
| 4,500 | 45,000 | **96.6** | 96.2 | - | 36.0 |

<p align="center"><img src="assets/tsne_test.png" width="62%" alt="t-SNE of DINOv2 features of 5,000 test images, coloured by class"></p>

The t-SNE map above was computed from the frozen features alone, and the colours were added afterwards. Most classes already form separate clusters, which explains why so few labels are needed: a classifier only has to draw boundaries between groups that the backbone has already separated. The animal classes sit close together, and cat and dog overlap the most. The confusion matrix of the full-data linear probe shows the same pair as the main source of error (cat 92.6 % and dog 93.5 % correct, with 4 to 5 % of each predicted as the other).

<p align="center">
  <img src="assets/retrieval.png" width="58%" alt="Nearest training images for six test queries">
  <img src="assets/confusion_matrix.png" width="40%" alt="Confusion matrix of the linear probe">
</p>

## Method

| Step | Details |
|---|---|
| Features | DINOv2 ViT-S/14 (`vit_small_patch14_dinov2.lvd142m`, 21.6 M parameters, via timm), frozen; images resized from 32 to 168 pixels (12 × 12 patches) with bicubic interpolation; 384-dimensional CLS embedding |
| Linear probe | multinomial logistic regression on standardised features |
| k-NN | cosine similarity, 20 neighbours, votes weighted by exp(similarity / 0.07), as in the DINO evaluation protocol (Caron et al., 2021) |
| ResNet baseline | 0.7 M-parameter ResNet (three stages of two residual blocks, 32 to 128 channels) on 32-pixel images, random crops and flips, SGD with Nesterov momentum and a cosine schedule; at least 400 steps, otherwise 50 epochs |
| Splits | 500 training images per class are held out for validation; labelled subsets are drawn only from the remaining 4,500 per class; all accuracies are on the official test set |

**Hyperparameters were chosen once, not per budget.** The logistic-regression strength C and the number of neighbours k were picked on the validation split with 100 labels per class and then kept fixed (C = 0.005, k = 20; the validation accuracy changed by less than half a point across the whole C grid). Tuning them again for each budget would have used 5,000 validation labels to evaluate a classifier that claims to need only ten per class, which is the kind of hidden label use that Oliver et al. (2018) warned about in semi-supervised learning.

**About the ResNet runs.** The baseline was trained on a laptop CPU, which limited how far it could go: budgets of 5 and 10 labels per class use three seeds, and 25 to 250 per class use one seed each, so those four values carry no standard deviation. Every subset uses the same recipe, fixed before any result was seen. The ResNet was not trained on more than 250 labels per class; for reference, ResNets trained on all 50,000 CIFAR-10 images with a long schedule reach above 90 % (He et al., 2016), so the gap shown here is a property of the low-label regime and not a claim that frozen features beat supervised training at full scale.

## Reproducing

CIFAR-10 must be available in its Python format; set `CIFAR10_ROOT` to the extracted `cifar-10-batches-py` folder. The DINOv2 weights are downloaded by timm on first use.

```bash
pip install -r requirements.txt
cd src
python -m levision.features --out ../features --img-size 168           # about 65 minutes on a laptop CPU
python -m levision.cnn --budgets 5 10 --seeds 0 1 2 --out ../results/cnn.csv
python -m levision.cnn --budgets 25 50 100 250 --seeds 0 --out ../results/cnn.csv
python -m levision.run --features ../features --out ../results --figures ../assets
python -m levision.report --results ../results --figures ../assets   # table and summary figures
cd .. && PYTHONPATH=src pytest -q tests
```

## Layout

```text
src/levision/
  data.py       CIFAR-10 loading and balanced label-budget sampling
  features.py   frozen DINOv2 embedding of all 60,000 images
  probe.py      validation split, linear probe, weighted k-NN
  cnn.py        ResNet baseline trained from scratch
  run.py        budget sweep, hyperparameter choice, figures
  report.py     results table and summary figures from the saved CSVs
  plots.py      figures used in this README
tests/          sampling, split separation, probes, augmentation, model shapes
results/        every number quoted above, as CSV and JSON
```

## Limitations

CIFAR-10 images are small and cover ten everyday object classes that resemble the web images on which DINOv2 was trained; the advantage of frozen features is likely to shrink on data far from that distribution, such as medical or satellite imagery. Only the CLS embedding at one resolution was used, and fine-tuning the backbone would raise the high-budget accuracy further at a much higher compute cost.

## References

- Oquab, M. et al. (2023). DINOv2: Learning robust visual features without supervision. arXiv:2304.07193.
- Caron, M. et al. (2021). Emerging properties in self-supervised vision transformers. *ICCV*.
- Oliver, A., Odena, A., Raffel, C., Cubuk, E. D. and Goodfellow, I. (2018). Realistic evaluation of deep semi-supervised learning algorithms. *NeurIPS*.
- He, K., Zhang, X., Ren, S. and Sun, J. (2016). Deep residual learning for image recognition. *CVPR*.
- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. Technical report, University of Toronto.
