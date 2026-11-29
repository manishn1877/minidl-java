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

## Contents

[Why MiniDL](#why-minidl) · [Features](#features) · [Quick start](#quick-start) · [How it works inside](#how-minidl-works-inside) · [Handwriting recognition](#handwriting-recognition) · [**Camera finger tracking in Java**](#camera-finger-tracking-in-java) · [Results](#measured-results) · [Project structure](#project-structure) · [Testing](#testing-and-ci) · [Limitations](#limitations) · [Documentation](#documentation) · [Contributing](#contributing) · [License](#license)

## Why MiniDL

Anyone can call `model.fit()`. MiniDL shows what happens **inside** `fit()`: every tensor operation, every layer's forward and backward pass, the optimizer, the file format and the server are plain, readable Java (about 85 classes, no dependencies, JDK 17 or newer). It is also complete enough to train real models: a small CNN reaches 99% on MNIST digits on one CPU core, a small Transformer writes Shakespeare-like text, and 332 automated tests (including numerical gradient checks) guard it.

It is an **educational and experimental** library, not a replacement for PyTorch or TensorFlow: it runs on the CPU and is not tuned for very large models (see [Limitations](#limitations)).

## Features

| Area | What is in the repository |
|---|---|
| Tensors | 2-D `Tensor` and N-dimensional `NDTensor` (views, broadcasting, batched matmul); multi-threaded blocked matrix multiply; optional SIMD kernels through the Java Vector API (7 to 28× faster matrix multiply) |
| Layers | `Dense`, `Conv2D` (stride, padding, dilated, grouped, depthwise), `MaxPool2D`, `AvgPool2D`, `BatchNorm`, `BatchNorm2D`, `LayerNorm`, `Dropout`, `Residual`, `LSTM`, `Embedding`, `CausalSelfAttention`, ResNet builder |
| Training | Losses (MSE, MAE, BCE, softmax cross-entropy), SGD / momentum / Adam / AdamW / RMSProp, learning-rate schedules, gradient clipping, validation, early stopping, FP16 and bfloat16 mixed precision with loss scaling |
| Gradients | Hand-written `backward()` in every layer **and** an autograd engine (`Var`, `AutoLayer`), both checked against numerical gradients |
| Model files | Text and binary formats; SafeTensors (PyTorch layout) export and import |
| Shrinking | bfloat16, int8 and int4 quantization (prediction only) |
| Serving | Local HTTP model server: batching, worker pools, queue limits, Prometheus metrics |
| Data | MNIST, EMNIST, CIFAR-10, text and BPE tokens, memory-mapped data, augmentation |
| Applications | **Handwriting recognition** (digits and letters) and a **browser-camera finger tracker** whose image processing runs in Java |

## Quick start

You need a JDK 17 or newer (with `javac`). Nothing else.

```bash
git clone https://github.com/manishn1877/minidl-java.git
cd minidl-java
./run.sh                                  # compile, run all tests (twice: portable and Vector API kernels), run demos
./build-jar.sh                            # dist/minidl-1.5.1.jar (+ sources and javadoc jars)

java -jar dist/minidl-1.5.1.jar help      # list every command
./run-web.sh                              # handwriting app on http://localhost:8080
java -jar dist/minidl-1.5.1.jar camera    # camera app on http://localhost:8080/camera
```

With Maven (no dependencies): `mvn verify`. More options (Windows, Vector API flags): [guide, section 2](docs/GUIDE.md#2-quick-start).

### A first model

Learn XOR, a problem a straight line cannot solve (this exact program was compiled and run: it ends at 100% accuracy):

```java
import minidl.*;
import java.util.Random;

public class Example {
    public static void main(String[] args) {
        Random rnd = new Random(1);
        Tensor x = Tensor.of(new double[][]{{0, 0}, {0, 1}, {1, 0}, {1, 1}});
        Tensor y = Tensor.of(new double[][]{{1, 0}, {0, 1}, {0, 1}, {1, 0}});   // one-hot labels, 2 classes

        Sequential model = new Sequential()
            .add(new Dense(2, 8, rnd)).add(new Activations.Tanh())
            .add(new Dense(8, 2, rnd));                       // raw scores, no softmax here

        model.fit(x, y, new Losses.SoftmaxCrossEntropy(), new Optimizers.Adam(0.05), 300, 4, 0, 100);
        System.out.println("accuracy = " + model.accuracy(x, y));
    }
}
```

Build it as a library: `./build-jar.sh`, then put `dist/minidl-1.5.1.jar` on the classpath ([jar and Maven usage](docs/GUIDE.md#18-use-it-as-a-library-jar-and-maven), [recipes for regression, classification and more](docs/GUIDE.md#9-use-it-in-your-own-project)).

## How MiniDL works inside

<p align="center"><img src="docs/img/architecture-overview.svg" alt="MiniDL architecture overview: data, tensors, layers, loss, optimizer, model lifecycle and applications" width="100%"></p>

Not every model uses every box. A plain Dense network never touches convolution or attention, quantized models are for prediction only, and the camera tracker uses no neural network at all.

### Training: tensors forward, gradients backward

<p align="center"><img src="docs/img/training-loop.svg" alt="Forward pass produces scores and a loss; backward pass sends gradients through the layers in reverse; the optimizer updates parameters" width="100%"></p>

1. **Forward.** A batch is a tensor of shape `N × features`. Each `Layer.forward()` turns its input into an output and remembers what its backward pass will need.
2. **Loss.** A `Loss` compares the scores with the labels and returns one number plus the gradient with respect to the scores.
3. **Backward.** `Layer.backward()` runs in reverse order: each layer fills `Param.grad` for its own weights and returns the gradient for the layer before it.
4. **Update.** `Optimizer.step()` reads every `Param.grad` and changes `Param.value`. The next batch starts.
5. **Inference** is step 1 only: no loss, no gradients, no updates.

### A CNN, with its real shapes

<p align="center"><img src="docs/img/cnn-dataflow.svg" alt="Digit CNN: 1x28x28 input, convolution, ReLU, max pooling, convolution, ReLU, max pooling, dense layers, 10 scores" width="100%"></p>

This is the real digits model (27,562 weights, layer table in [`docs/logs/mnist-cnn-aug-8-epochs.log`](docs/logs/mnist-cnn-aug-8-epochs.log)). **Convolution** slides a small filter over the image, reusing the same few weights everywhere. **ReLU** keeps positive responses. **Max pooling** keeps the strongest value in every 2×2 window, so the map shrinks (26→13, 11→5) while the strongest features survive, and the next convolution sees a larger part of the digit. The 16×5×5 = 400 values then go through **Dense** layers to 10 class scores; the largest score is the prediction. In the backward pass max pooling sends gradient only to the position that was the maximum.

### LSTM, Transformer, autograd, quantization

```mermaid
flowchart LR
    subgraph LSTM["LSTM layer: loops over time steps (full backpropagation through time)"]
        direction LR
        X1["x at step t"] --> G["Gates computed from x and previous hidden state: input, forget, output, candidate"]
        H0["h and c from step t-1"] --> G
        G --> C1["New cell state c"]
        G --> H1["New hidden state h"]
        C1 --> NEXT["to step t+1"]
        H1 --> NEXT
    end
```

```mermaid
flowchart TB
    subgraph TR["Transformer as built in CharTransformerDemo (pre-norm)"]
        direction TB
        T0["Token ids"] --> E["Embedding: token vector + position vector"]
        E --> B1["Residual block 1: LayerNorm then CausalSelfAttention, added back to the input"]
        B1 --> B2["Residual block 2: LayerNorm then Dense 4D, GELU, Dense D, added back to the input"]
        B2 --> R["Repeat for each transformer layer"]
        R --> LN["Final LayerNorm"]
        LN --> OUT["Dense to vocabulary scores, or TiedOutput sharing the embedding table"]
    end
```

- **LSTM** carries a hidden state and a cell state through a sequence, trained with full backpropagation through time. In the test suite it learns a memory task (99%).
- **Causal self-attention:** each token compares its query with the keys of *earlier* tokens only (a test proves the future cannot leak), turns the scores into weights with softmax and mixes their values. The Transformer is a stack of ordinary layers (`Embedding`, `Residual`, `LayerNorm`, `CausalSelfAttention`, `Dense`), so it trains with the same loop.

```mermaid
flowchart LR
    A["Var x and Var w: values + empty grads"] --> B["x.matmul(w)"] --> C["relu()"] --> D["mseLoss(target)"]
    D -->|"loss.backward(): visit the graph in reverse order"| C
    C -->|"each node adds its share to its parents' grad"| B
    B --> E["w.grad is filled in"]
```

`Var` records every operation with its inputs and a small function that adds that operation's share of the gradient to its parents; `loss.backward()` visits the graph in reverse. A transformer built only from autograd layers reproduces the hand-written one (worst gradient difference about 8×10⁻⁷).

```mermaid
flowchart LR
    TR["Trained float32 model"] --> SV["ModelIO: text or binary file / SafeTensors"]
    SV --> LD["Load into Sequential"]
    LD --> Q["Quantizer: bfloat16, int8 or int4"]
    Q --> PRED["Prediction-only layers (backward throws)"]
    LD --> SRV
    PRED --> SRV["ModelServer: queue, workers with their own model copy, dynamic batches"]
    SRV --> API["REST: /predictions/name, /models, /metrics"]
```

Quantized layers (`QuantizedDense`, `QuantizedConv2D`, `QuantizedDense4`, `BF16Dense`) store weights in fewer bits and shrink model files; they are **not** automatically faster (the measured int8 path is slower than SIMD float32). `ModelServer` gives every worker its own model copy, collects requests into one matrix and runs one forward pass per batch.

More diagrams and explanations: **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)**.

## Handwriting recognition

<p align="center"><img src="docs/img/handwriting-pipeline.svg" alt="Handwriting inference: canvas, crop, resize and centre, 28x28 input tensor, hidden layers, output scores, predicted character; training adds loss, backpropagation and an optimizer" width="100%"></p>

**[Open the handwriting app](https://manishn1877.github.io/minidl-java/handwriting.html)** (needs `./run-web.sh` on your computer).

1. **Pixels become numbers.** The browser canvas goes to Java; `DigitPreprocess` crops to the ink and resizes it to match the training data (digits: longest side 20 px, centred by centre of mass; letters: 24 px, centred by bounding box) inside a 28×28 grid with values from 0 to 1. That grid is the input tensor.
2. **Hidden layers** (convolution, pooling, dense) turn the tensor into features, then into one score per class (10 digits, 26 letters, 36, 52 or 62 classes).
3. **Prediction.** `DigitRecognizer` takes the highest score (optionally averaged over four 1-pixel shifts) and the page shows the six best candidates. Capital versus small letters also use the character's height relative to the line (`LetterCase`).
4. **Learning.** The models were trained with the loop above (loss, backpropagation, Adam). The live app only runs the forward pass, except the optional *teach it* feature, which takes a few small training steps on a drawing you corrected.

Details: [guide, sections 17 and 22](docs/GUIDE.md#17-handwriting-recognition-web-app-digits-and-letters).

## Camera finger tracking in Java

**[Open the camera app](https://manishn1877.github.io/minidl-java/camera.html)** (needs the Java server on your computer: `java -jar dist/minidl-1.5.1.jar camera`).

This is one of the most interesting parts of the project. The **browser** only captures the picture; **every image-processing decision is made by Java code in this repository** (`HandTracker`), with no Python, OpenCV or neural network. It demonstrates a complete computer-vision pipeline in plain Java.

<p align="center"><img src="docs/img/camera-pipeline.svg" alt="Camera pipeline: webcam, browser frame capture, JPEG encoding, HTTP POST to the local Java server, HandTracker image processing, JSON result, browser overlay" width="100%"></p>

```mermaid
sequenceDiagram
    participant Cam as Webcam
    participant Web as Browser (camera.html)
    participant Srv as Local Java server
    participant HT as HandTracker
    Cam->>Web: live video
    Web->>Web: draw frame at 320 px wide, encode JPEG quality 0.7
    Web->>Srv: POST api/hand (JPEG bytes, X-MiniDL header)
    Srv->>HT: decode image, process(frame, time, zone)
    HT-->>Srv: hands, palm, tips, hull, outline, rejected blobs, ms
    Srv-->>Web: JSON
    Web->>Web: draw overlay, pen logic, FPS
```

### Why a browser plus Java?

The JDK has no webcam API. The browser can open the camera safely on `http://localhost`, so it does that one job and sends small JPEG pictures to your own Java program. Nothing leaves your computer.

### What happens to every frame

1. **Capture (browser, `web/camera.html`).** `getUserMedia` opens the webcam. A canvas copies the video frame at 320 pixels wide, `canvas.toDataURL('image/jpeg', 0.7)` encodes it as **JPEG (quality 0.7)**, the base64 text is turned back into raw bytes, and they are POSTed to `api/hand` on the local server, with an `X-MiniDL` header, at most about every 60 ms.
2. **Receive (Java, `HandwritingServer`).** The server accepts only requests from your own computer. A picture over 3 MB or 2.5 million pixels is refused before it is decoded; `ImageIO` then decodes the JPEG into a `BufferedImage`.
3. **Skin mask (`HandTracker`).** Every pixel is scored as skin or not. If you calibrated (cover the 9 green squares with your palm and press **Z**), a hue/saturation histogram of *your* skin under *your* light is used (back-projection); otherwise a general YCrCb skin-colour rule is used. The result is smoothed, thresholded, then eroded and dilated to remove noise.
4. **Background learning (key **B**).** With your hands out of the picture, 15 frames become a per-pixel mean and spread. After that only what is **new** compared with that reference can be a hand, so a resting face, wall or shelf is background. The reference follows slow light changes.
5. **Hand regions.** Connected blobs are found; the two biggest that are large enough become candidate hands. Without a learned background, **wave to start** requires a skin blob to move before it counts, so a still face or wooden wall never becomes a hand.
6. **Rejection, with reasons.** A blob with 2 or more enclosed holes (eyes, mouth) is face-like; a blob over 30% of the picture or touching 3 edges is a wall; a sliver without a palm is an edge. Rejected blobs are returned and drawn as grey dashed boxes with the reason, so you can see why something was ignored.
7. **Hand geometry.** *Palm:* a distance transform finds the centre of the biggest circle that fits inside the hand. *Outline and hull:* the boundary is traced and Andrew's monotone-chain convex hull is computed. *Valleys:* convexity defects (deep dents between hull points) mark the gaps between fingers.
8. **Fingertips and finger count.** Hull corners far beyond the palm circle, narrow near the tip and not on the picture border are fingertips; close ones are merged. The number of tips (0 to 5) is the finger count, and the farthest tip is the pointer. The count maps to a gesture: 0 FIST, 1 POINT, 2 PEACE, 3 THREE, 4 FOUR, 5 OPEN PALM.
9. **Tracking and smoothing.** Hands keep their slot between frames (up to two hands). A Kalman filter (`Kalman1D`) smooths the pointer, estimates its speed and keeps predicting for a few frames if the hand is lost.
10. **Result (Java → browser).** The server answers with JSON: hands, finger counts, palm, pointer, tips, hull, valleys, outline, rejected blobs and the processing time. The browser draws the outline (cyan), hull (yellow), valleys (blue), tips (red), palm (magenta), pointer (green cross), gesture, FPS and server time over the live video.

Typical processing time is about **5 ms per picture** (24 ms worst case measured); through the page the simulated test reaches about **13 FPS**.

### Air-writing, and how it connects to handwriting recognition

In **Draw** mode one finger draws, two fingers move without drawing, a fist lifts the pen and an open palm held for 1.5 s clears. The strokes are painted on a canvas by the browser. When you stop, the page sends that drawing to `api/predict` and the **handwriting CNN** (the separate system above) reads it. So the tracker supplies the pen position and the CNN supplies the character: two independent stages that share only the local server.

### Endpoints

`POST /api/hand` (JPEG body; optional `?t=`, `?mask=1`, `?wave=0|1`, `?face=0|1`, `?zone=x0,y0,x1,y1`), `POST /api/hand/background?step=begin|add|done|clear`, `POST /api/hand/calibrate`, `POST /api/hand/reset`, `GET /api/hand/config`. Details and safety limits: [guide, section 23](docs/GUIDE.md#23-finger-tracking-with-the-camera-phase-7).

### Honest limits

- It is **classical computer vision** (colour, geometry, background), not a neural network. It counts fingers but does not know *which* finger is which, so thumbs-up, rock or OK signs are not recognised (that needs a trained landmark model).
- Skin-coloured walls, strong coloured light, a moving camera or a big light change confuse it; press **B** again after moving the camera. Keep your face and arms out of the picture or learn the background.
- The face rule is a shape test (eyes must appear as holes in the skin mask) and may miss some real faces.
- **Tested with drawn hands and a simulated browser, not measured on real webcams** (see [Results](#measured-results)).
- **Android:** this repository contains **no Android implementation**. Only the browser + local Java server workflow above exists; a native Android client would be a future integration.

The tracking ideas follow two public projects (no code copied): [`amarlearning/Finger-Detection-and-Tracking`](https://github.com/amarlearning/Finger-Detection-and-Tracking) and [`sparshsinghal1618/finger-track`](https://github.com/sparshsinghal1618/finger-track).

## Measured results

Single recorded runs on the maintainer's machine, on held-out test sets. The **[results dashboard](https://manishn1877.github.io/minidl-java/report.html)** has the charts, confusion matrix, loss curves and the source of every number; [docs/RESULTS.md](docs/RESULTS.md) has the detailed tables.

| Model | Classes | Weights | Test accuracy |
|---|---:|---:|---:|
| Digits (MNIST) | 10 | 27,562 | **99.02%** |
| Letters A–Z (EMNIST) | 26 | 110,682 | **93.71%** |
| Digits + letters | 36 | 111,972 | **93.60%** |
| Upper + lower case letters | 52 | 168,628 | **85.23%** |
| Digits + upper + lower | 62 | 170,558 | **86.02%** |

| Experiment | Result |
|---|---|
| CIFAR-10 colour photos, 156,074-weight CNN | 70.64% (random: 10%) |
| ResNet on MNIST, 4 epochs, 12,000 images | 97.60% |
| Tiny Shakespeare Transformer, 3,000 steps | 2.39 bits per character (random: 6.02) |
| Autograd vs hand-written gradients | worst difference about 8×10⁻⁷ |
| Quantizing the digit CNN: float32 / bfloat16 / int8 / int4 | 107.7 / 56.4 / 27.6 / 17.8 KB with accuracy within about 0.2 points (6× smaller at int4) |

Accuracy of the same digit architecture varies between runs (98.90% to 99.19% in three recorded runs), so read small differences with care.

**Camera tracker: controlled tests, not real-world accuracy.** 72 of 72 drawn, JPEG-compressed hand cases counted correctly (4 skin tones, 3 sizes, 0 to 5 fingers); 0 hands invented in empty pictures; a drawn room with a wooden wall, shelf, face and hand finds only the hand; about 5 ms per picture; 13 FPS in a simulated browser. A real webcam with a real face and room was exercised manually but **no accuracy was measured**.

## Project structure

```
src/minidl/         the whole library, demos, tests and servers (Java, about 85 classes)
src-vector/minidl/  optional SIMD kernel (Java Vector API)
web/                handwriting app (index.html) and camera app (camera.html)
docs/               GitHub Pages site, GUIDE.md, ARCHITECTURE.md, RESULTS.md, img/, logs/
report.html         results dashboard (identical copy in docs/report.html)
run.sh  build-jar.sh  run-web.sh  get-*.sh  train-all.sh   build, test, serve, download data
pom.xml  .github/workflows/ci.yml                         Maven build and CI
```

| Key files | Purpose |
|---|---|
| `Tensor`, `NDTensor`, `GemmKernel` | Numbers, shapes and fast matrix multiply |
| `Layer`, `Dense`, `Conv2D`, `LSTM`, `CausalSelfAttention` | Layers with forward and backward |
| `Var`, `AutoLayer` | Autograd |
| `Sequential`, `Trainer`, `Optimizers`, `Losses` | Models and training |
| `ModelIO`, `SafeTensors`, `Quantizer` | Saving, loading, shrinking |
| `ModelServer`, `ModelPool` | HTTP model serving |
| `HandwritingServer`, `DigitPreprocess`, `DigitRecognizer` | Handwriting app backend |
| `HandTracker`, `Kalman1D` | Camera hand tracking |
| `Tests.java` | 332 checks, no JUnit needed |

Full project map: [guide, section 4](docs/GUIDE.md#4-project-map).

## Testing and CI

`./run.sh` compiles the library and runs the suite twice (portable kernels, then Vector API kernels); it currently prints **332 passed, 0 failed**. The tests include numerical gradient checks for the layers and the whole Transformer, autograd against hand-written layers, all 65,536 FP16 bit patterns, save/load and SafeTensors round trips, the handwriting and model servers, and the camera tracker (drawn hands, drawn rooms, background learning, endpoints and size limits). GitHub Actions runs `./run.sh`, `./build-jar.sh` and a jar check on **Java 17 and 21**.

## Limitations

- CPU only, single machine; not meant for large models. Training times depend on the computer.
- Quantized layers are for prediction and are currently not faster than SIMD float32.
- The optional SIMD path needs a JDK with the incubating Vector API.
- SafeTensors import/export has not been tested with a file written by real PyTorch.
- The camera tracker has the limits listed above; the handwriting page needs the Java server on the same computer and is meant for one user at a time.

More: [guide, section 12](docs/GUIDE.md#12-limits-be-honest-about-these).

## Documentation

| I want to... | Go to |
|---|---|
| See diagrams of every component | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) |
| Learn step by step with real numbers | [docs/GUIDE.md](docs/GUIDE.md#5-step-by-step-with-real-examples) |
| Use MiniDL in my own code | [Recipes](docs/GUIDE.md#9-use-it-in-your-own-project) |
| Add a layer | [Add your own layer](docs/GUIDE.md#10-add-your-own-layer) |
| Run the model server | [Model server](docs/GUIDE.md#19-model-server-phase-6) |
| Troubleshoot or read the glossary | [Troubleshooting](docs/GUIDE.md#14-troubleshooting), [Glossary](docs/GUIDE.md#15-glossary) |
| See all results and tests | [Results dashboard](https://manishn1877.github.io/minidl-java/report.html), [docs/RESULTS.md](docs/RESULTS.md) |
| See what changed | [CHANGELOG.md](CHANGELOG.md) |

## Contributing

Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md). In short: keep it pure Java, add a test with every change, run `./run.sh` (it must end with `0 failed`) and open a pull request.

## License

MIT. See [`LICENSE`](LICENSE). Built by Manish Gowda N.
