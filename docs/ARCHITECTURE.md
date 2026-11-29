<!-- Moved out of README.md so the README stays short. Nothing was removed. -->
[← Back to the README](../README.md) · [Full guide and tutorial](GUIDE.md) · [Results dashboard](https://manishn1877.github.io/minidl-java/report.html)

# How MiniDL works inside

<p align="center"><img src="img/architecture-overview.svg" alt="MiniDL architecture overview: data, tensors, layers, loss, optimizer, model lifecycle and applications" width="100%"></p>

Not every model uses every box. A plain `Dense` network never touches convolution or attention, the camera tracker uses no neural network at all, and quantized models are for prediction only.

## Training: tensors forward, gradients backward

<p align="center"><img src="img/training-loop.svg" alt="Forward pass produces scores and a loss; backward pass sends gradients through the layers in reverse; the optimizer updates parameters" width="100%"></p>

1. **Forward propagation.** A batch is a tensor of shape `N × features`. Each `Layer.forward()` turns its input tensor into an output tensor and remembers what its backward pass will need.
2. **Loss.** A `Loss` compares the final scores with the labels and returns one number (how wrong) plus the gradient of that number with respect to the scores.
3. **Backpropagation.** `Sequential.backward()` walks the layers in reverse. Each `Layer.backward()` receives the gradient with respect to its output, fills `Param.grad` for its own weights, and returns the gradient with respect to its input for the layer before it.
4. **Optimizer.** `Optimizer.step()` reads every `Param.grad` and updates `Param.value`. Then the next batch begins.
5. **Inference** is only step 1: no loss, no gradients, no updates.

A hand-checkable example is in [Section 3](GUIDE.md#3-the-big-idea-in-plain-words); each step is built up in code in [Section 5](GUIDE.md#5-step-by-step-with-real-examples).

## A CNN, step by step

<p align="center"><img src="img/cnn-dataflow.svg" alt="Digit CNN: 1x28x28 input, convolution, ReLU, max pooling, convolution, ReLU, max pooling, dense layers, 10 scores" width="100%"></p>

The diagram is the real digit model (27,562 weights; the shapes are the layer table in [`docs/logs/mnist-cnn-aug-8-epochs.log`](logs/mnist-cnn-aug-8-epochs.log)):

- **Convolution** slides a small filter over the image. The same few weights are reused everywhere, so the layer needs 80 weights for 8 filters instead of one weight per pixel.
- **ReLU** keeps positive responses and zeroes the rest, which lets stacked layers learn curved decision boundaries.
- **Max pooling (2×2)** keeps the strongest value in every 2×2 window, so spatial size halves (26→13, then 11→5) while the strongest feature responses survive. Fewer positions means fewer weights and more tolerance to small shifts.
- **Deeper convolution** works on pooled maps, so each value reflects a larger patch of the digit: from strokes and edges towards parts of digits.
- **Dense layers** combine the 16×5×5 = 400 values into 64 features and then 10 class scores; the largest score is the prediction. There is no separate flatten layer: MiniDL stores a batch as `N × (C·H·W)`.
- **Backward:** the loss gradient enters at the 10 scores and returns through every layer. Max pooling sends the gradient only to the position that was the maximum; convolution and dense layers also store weight gradients.

## LSTM and Transformer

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

- **LSTM** (`LSTM.java`) carries a hidden state and a cell state through a sequence, so what it read earlier can influence later steps. It can return the last output or the whole sequence. In the test suite it learns a memory task (99%).
- **Causal self-attention** (`CausalSelfAttention.java`): every token compares its query with the keys of earlier tokens (never later ones), turns the scores into weights with softmax and mixes their values. Several heads do this side by side. A test proves the future cannot leak into earlier predictions. The `T × T` attention table is not stored; backward recomputes it.
- The Transformer is a **stack of `Residual`, `TokenWise`, `LayerNorm`, `Dense` and `CausalSelfAttention` layers**, not a separate engine, so it trains with the same loop. See [Step 23](GUIDE.md#step-23-attention-and-a-tiny-transformer-embedding-causalselfattention-tokenwise-reshape).

## Autograd: gradients without hand-written backward

```mermaid
flowchart LR
    A["Var x and Var w: values + empty grads"] --> B["x.matmul(w)"] --> C["relu()"] --> D["mseLoss(target)"]
    D -->|"loss.backward(): visit the graph in reverse order"| C
    C -->|"each node adds its share to its parents' grad"| B
    B --> E["w.grad is filled in"]
```

`Var` records every operation with its inputs and a small function that adds that operation's share of the gradient to its parents. `loss.backward()` visits the recorded graph in reverse topological order. `AutoLayer` / `AutoLayers` wrap such code as ordinary layers, so hand-written and autograd layers can be mixed in one `Sequential`. A transformer built only from autograd layers reproduces the hand-written transformer's loss and gradients (worst gradient differs by about 8×10⁻⁷ of the gradient size; see [Step 31](GUIDE.md#step-31-layers-written-with-autograd-autolayer-autolayers)).

## Quantization, saving, loading and serving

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

Quantized layers (`QuantizedDense`, `QuantizedConv2D`, `QuantizedDense4`, `BF16Dense`) store weights in fewer bits and are for **prediction only**. They shrink model files; they are not automatically faster (the README's [efficiency section](GUIDE.md#6-efficiency-less-memory-more-speed) measured them slower than the SIMD float32 path). The server collects requests into one matrix and runs one forward pass per batch ([Section 19](GUIDE.md#19-model-server-phase-6)).

## Handwriting recognition: from pixels to a character

<p align="center"><img src="img/handwriting-pipeline.svg" alt="Handwriting inference: canvas, crop, resize and centre, 28x28 input tensor, hidden layers, output scores, predicted character; training adds loss, backpropagation and an optimizer" width="100%"></p>

- **Pixels become numbers.** The browser canvas is sent to Java; `DigitPreprocess` crops to the ink and resizes it to match the training data (digits: longest side 20 px, centred by centre of mass; letters: 24 px, centred by bounding box) inside a 28×28 grid. Each pixel becomes a value between 0 and 1 in the input tensor.
- **Hidden layers.** The convolution, pooling and dense layers of the chosen model (digits, letters, 36, 52 or 62 classes) transform the tensor into features and then into one score per class.
- **Prediction.** `DigitRecognizer` takes the highest score (optionally averaged over four 1-pixel shifts); the page also shows the six best candidates.
- **Learning.** Training used the loop above: a loss compares scores with the true label and backpropagation adjusts the weights. The live app only runs the forward pass, except for the optional *teach it* feature, which takes a few small training steps on a corrected drawing.
- **Open it:** [handwriting application](https://manishn1877.github.io/minidl-java/handwriting.html) (existing application, linked, not duplicated). Details in [Section 17](GUIDE.md#17-handwriting-recognition-web-app-digits-and-letters) and [Section 22](GUIDE.md#22-capital-and-small-letters-and-the-new-writing-modes-140).

## The Java camera feature

<p align="center"><img src="img/camera-pipeline.svg" alt="Camera pipeline: webcam, browser frame capture, JPEG encoding, HTTP POST to the local Java server, HandTracker image processing, JSON result, browser overlay" width="100%"></p>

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

**What actually happens** (verified in `web/camera.html`, `HandwritingServer.java` and `HandTracker.java`):

1. The browser opens the webcam (the JDK has no webcam API) and copies a frame onto a canvas 320 px wide.
2. The canvas is encoded as JPEG (quality 0.7) and the bytes are POSTed to `api/hand` on the local Java server, at most about once per 60 ms. Pictures over 3 MB or 2.5 million pixels are refused before decoding.
3. Java decodes the JPEG and `HandTracker` works on pixels, not on a neural network:
   - **Skin mask:** a hue/saturation histogram learned from your palm (9 calibration squares), or a general YCrCb skin rule; smoothed, thresholded, eroded and dilated.
   - **Background learning (key B):** 15 hand-free frames become a per-pixel mean and spread; afterwards only *new* regions can be hands, so a resting face, wall or shelf is background. Without it, **wave to start** requires a skin blob to move before it becomes a hand.
   - **Rejection with reasons:** a blob with 2 or more enclosed holes (eyes, mouth) is face-like, a blob over 30% of the picture or touching 3 edges is a wall, a sliver with no palm is an edge. Rejected blobs are returned and drawn dashed grey with the reason.
   - **Hand geometry:** connected blobs → palm circle (distance transform) → traced outline → Andrew's convex hull → convexity defects (valleys) → fingertips (far from the palm, narrow near the tip, not on the picture border) → finger count 0 to 5.
   - **Tracking:** hands keep their slot between frames; a Kalman filter (`Kalman1D`) smooths the pointer, estimates speed and coasts for a few frames when the hand is lost.
4. Java returns JSON (hands, tips, hull, valleys, outline, rejected, processing time) and the browser draws the overlay.

**Why it is interesting:** the browser only provides the camera and the canvas; every image-processing decision is made by Java code in this repository, with no Python or OpenCV process. It is a classical computer-vision pipeline, **not a neural network**, which is why it cannot tell which finger is which or recognise thumbs-up or OK signs.

**Air-writing and its link to handwriting recognition.** In *Draw* mode one finger draws, two fingers move without drawing, a fist lifts the pen and an open palm held for 1.5 s clears. The strokes are drawn on a canvas by the browser; when you stop, the camera page sends that drawing to `api/predict` (`mode`, optional test-time augmentation) and the **handwriting CNN** reads it. So the tracker produces the pen position and the CNN produces the character: two separate stages.

**Android:** the repository contains **no Android implementation**. Only the browser + local Java server workflow above exists. A native Android client would be a future integration (it would need its own camera capture and transport).

Open the [camera application](https://manishn1877.github.io/minidl-java/camera.html) (needs the local Java server). Full API, limits and tests: [Section 23](GUIDE.md#23-finger-tracking-with-the-camera-phase-7).
