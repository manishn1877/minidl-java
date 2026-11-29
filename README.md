<div align="center">

# MiniDL

### A deep learning library written from scratch in pure Java

Tensors, backpropagation, automatic differentiation, CNNs, LSTMs, Transformers, quantization and model serving, with **no external machine-learning library**. Small enough to read, complete enough to train real models.

[![CI](https://github.com/manishn1877/minidl-java/actions/workflows/ci.yml/badge.svg)](https://github.com/manishn1877/minidl-java/actions/workflows/ci.yml)
![Java 17+](https://img.shields.io/badge/Java-17%2B-ED8B00?logo=openjdk&logoColor=white)
![Version 1.5.1](https://img.shields.io/badge/version-1.5.1-22C55E)
![Dependencies 0](https://img.shields.io/badge/dependencies-0-8B5CF6)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[**Handwriting app**](https://manishn1877.github.io/minidl-java/handwriting.html) ·
[**Camera app**](https://manishn1877.github.io/minidl-java/camera.html) ·
[**Results dashboard**](https://manishn1877.github.io/minidl-java/report.html) ·
[**Project site**](https://manishn1877.github.io/minidl-java/) ·
[**Changelog**](CHANGELOG.md) ·
[**Contributing**](CONTRIBUTING.md)

</div>

> The two applications and the dashboard are static pages. The pages draw and capture; **a Java server running on your own computer does the recognising** (`./run-web.sh`, or `java -jar dist/minidl-1.5.1.jar web`). See [Website and GitHub Pages](docs/GUIDE.md#21-website-and-github-pages).

---

## What MiniDL does

MiniDL has everything needed to **define, train, save, shrink and serve** a neural network, in plain Java 17 with no dependencies: tensors, layers (Dense, Conv2D, pooling, normalization, Dropout, Residual, LSTM, Embedding, causal attention, ResNet), losses, SGD / Adam / AdamW / RMSProp, hand-written backpropagation **and** an autograd engine, text / binary / SafeTensors model files, bfloat16 / int8 / int4 quantization, a local model server, and data loaders (MNIST, EMNIST, CIFAR-10, text).

Two applications are built on it: **handwriting recognition** (digits and letters) and a **browser-camera finger tracker** whose image processing runs in Java. It is an educational and experimental library, not a replacement for production frameworks (see [limits](docs/GUIDE.md#12-limits-be-honest-about-these)).

<p align="center"><img src="docs/img/architecture-overview.svg" alt="MiniDL architecture overview" width="100%"></p>

Not every model uses every box: a plain Dense network has no convolution, quantized models are prediction-only, and the camera tracker is not a neural network. Forward/backward diagrams, the CNN shapes, LSTM, Transformer, autograd and serving are in **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## The two applications

| | Handwriting recognition | Camera finger tracking |
|---|---|---|
| What it does | Reads a drawn digit or letter | Finds hands and counts fingers (0 to 5) |
| How | Canvas, crop, 28×28 tensor, CNN, highest score | Browser sends JPEG frames to a local Java server; `HandTracker` uses skin colour, background learning, geometry and a Kalman filter. **Not a neural network.** |
| Open | [handwriting.html](https://manishn1877.github.io/minidl-java/handwriting.html) | [camera.html](https://manishn1877.github.io/minidl-java/camera.html) |
| Details | [Guide §17 and §22](docs/GUIDE.md#17-handwriting-recognition-web-app-digits-and-letters) | [Guide §23](docs/GUIDE.md#23-finger-tracking-with-the-camera-phase-7) |

Both pages need the Java server running on your own computer (`./run-web.sh`). Air-drawing in the camera app is read by the handwriting model. There is no Android implementation in this repository.

## Measured results

Single recorded runs on the maintainer's machine (held-out test sets). Detailed tables: [docs/RESULTS.md](docs/RESULTS.md). Full charts, confusion matrix, quantization, PyTorch comparison (different machines) and the exact source of every number: **[results dashboard](https://manishn1877.github.io/minidl-java/report.html)**.

| Model | Classes | Test accuracy |
|---|---:|---:|
| Digits (MNIST) | 10 | **99.02%** |
| Letters A–Z (EMNIST) | 26 | **93.71%** |
| Digits + letters | 36 | **93.60%** |
| Upper + lower case letters | 52 | **85.23%** |
| Digits + upper + lower | 62 | **86.02%** |

Also: CIFAR-10 70.64%, ResNet on MNIST 97.60%, Tiny Shakespeare 2.39 bits per character, int4 quantization 6× smaller for about 0.2 points, autograd vs hand-written gradients differing by about 8×10⁻⁷.
The camera tracker was checked on **drawn test images only** (72/72 hand/finger cases, no invented hands, about 5 ms per image); that is not real-webcam accuracy.
**332 automated tests pass** (`./run.sh`; CI runs Java 17 and 21).

## Quick start

You need JDK 17 or newer.

```bash
git clone https://github.com/manishn1877/minidl-java.git
cd minidl-java
./run.sh                                  # compile, run all tests (twice) and demos
./build-jar.sh                            # dist/minidl-1.5.1.jar
java -jar dist/minidl-1.5.1.jar help      # list commands
./run-web.sh                              # handwriting app on http://localhost:8080
java -jar dist/minidl-1.5.1.jar camera    # camera app on http://localhost:8080/camera
```

With Maven (no dependencies): `mvn verify`.

## Documentation

| I want to... | Go to |
|---|---|
| See how it works inside (diagrams) | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Learn step by step with real numbers | [docs/GUIDE.md](docs/GUIDE.md#5-step-by-step-with-real-examples) |
| Find a file | [Project map](docs/GUIDE.md#4-project-map) |
| Use MiniDL in my code | [Recipes](docs/GUIDE.md#9-use-it-in-your-own-project) and [jar / Maven](docs/GUIDE.md#18-use-it-as-a-library-jar-and-maven) |
| Add a layer | [Add your own layer](docs/GUIDE.md#10-add-your-own-layer) |
| Run the model server | [Model server](docs/GUIDE.md#19-model-server-phase-6) |
| Troubleshoot | [Troubleshooting](docs/GUIDE.md#14-troubleshooting) and [glossary](docs/GUIDE.md#15-glossary) |
| See every result and test | [Results dashboard](https://manishn1877.github.io/minidl-java/report.html) |
| Contribute | [CONTRIBUTING.md](CONTRIBUTING.md) · [CHANGELOG.md](CHANGELOG.md) |

## License

MIT. See [`LICENSE`](LICENSE). Built by Manish Gowda N.
