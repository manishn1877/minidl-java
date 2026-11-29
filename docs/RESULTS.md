[← Back to the README](../README.md) · [Results dashboard](https://manishn1877.github.io/minidl-java/report.html) · [Guide](GUIDE.md)

# Measured results (detailed tables)

> **How to read these numbers.** Each row says where it comes from. "Maintainer run" means a result recorded by the project maintainer on their own machine (the raw logs are not all in the repository). Automated tests are reproducible by anyone with `./run.sh`. Training times depend on the machine.

## Handwriting models (maintainer runs, held-out test sets)

| Model | Classes | Weights | Train time | Test accuracy |
|---|---:|---:|---:|---:|
| Digits (MNIST) | 10 | 27,562 | 103 s | **99.02%** |
| Letters A–Z (EMNIST) | 26 | 110,682 | 427 s | **93.71%** |
| Digits + letters | 36 | 111,972 | 1,176 s | **93.60%** |
| Upper + lower case letters | 52 | 168,628 | 448 s | **85.23%** |
| Digits + upper + lower | 62 | 170,558 | 957 s | **86.02%** |

The 99.02% digits figure is consistent with the confusion matrix on the [results dashboard](https://manishn1877.github.io/minidl-java/report.html) (9,902 of 10,000 test digits). A separate, longer augmented run documented in [Section 6](GUIDE.md#6-efficiency-less-memory-more-speed) and [Section 8](GUIDE.md#8-the-other-demos-including-real-mnist) reached 99.19%, and the checked-in log [`mnist-cnn-aug-8-epochs.log`](logs/mnist-cnn-aug-8-epochs.log) shows 98.90%. These are different training runs of the same architecture, which gives a feel for run-to-run variation: about 0.3 percentage points between the lowest and the highest.

## Other experiments

| Experiment | Result | Source |
|---|---|---|
| CIFAR-10 colour photos, 156,074-weight CNN, 8 epochs | 70.64% test accuracy (random: 10%) | README, [Step 32](GUIDE.md#step-32-cifar-10-colour-photos-cifarloader-cifardemo) |
| Character Transformer on Tiny Shakespeare, 3,000 steps | 2.39 bits per character (random: 6.02) | README, [Section 8](GUIDE.md#8-the-other-demos-including-real-mnist) |
| ResNet on MNIST, 4 epochs, 12,000 training images | 97.60% | [`mnist-resnet-4-epochs-12000-images.log`](logs/mnist-resnet-4-epochs-12000-images.log) |
| Autograd transformer vs hand-written transformer | worst gradient differs by about 8×10⁻⁷ | README Step 31, test suite |

## Quantization of the digit CNN

Three recorded runs of the same architecture. All three show the same pattern: roughly the same accuracy at a fraction of the size.

| Format | Size | Maintainer results report | README Section 6 (augmented run) | Checked-in log (8-epoch run) |
|---|---:|---:|---:|---:|
| float32 | 107.7 KB | 99.02% | 99.19% | 98.90% |
| bfloat16 | 56.4 KB | 99.02% | 99.19% | 98.91% |
| int8 | 27.6 KB | 98.99% | 99.17% | 98.90% |
| int4 (group 32) | 17.8 KB | 98.83% | 99.10% | 98.92% |

## Camera tracker: controlled tests, not real-world accuracy

| Check | Result | Kind of evidence |
|---|---|---|
| Counting fingers on drawn hands, JPEG-compressed (4 skin tones, 3 image sizes, 0 to 5 fingers) | 72 / 72 correct | Automated, synthetic images |
| Empty pictures | 0 hands invented | Automated, synthetic images |
| Time per picture | about 5 ms typical, 24 ms worst case | Measured in the 1.5.0 development run |
| Throughput through the page | 13 FPS | Simulated browser against the real server |
| Drawn room with wooden wall, shelf, face and hand | only the hand is found | Automated, synthetic images |
| Real webcam, real face and room | exercised manually by the maintainer; **no measured accuracy** | Qualitative only |

The synthetic tests do **not** prove accuracy with every real camera, light, skin tone or background.

## Test suite and CI

- `./run.sh` compiles the library, then runs the suite twice (portable kernels, then Vector API kernels). The suite currently prints **332 passed, 0 failed** (verified for this documentation update on JDK 21).
- GitHub Actions runs `./run.sh`, `./build-jar.sh` and a jar check on **Java 17 and 21**; both jobs passed on the camera PR #7.

Full tables, charts, the PyTorch comparison (different machines; read its caveats), training curves and the confusion matrix: **[open the results dashboard](https://manishn1877.github.io/minidl-java/report.html)**.
