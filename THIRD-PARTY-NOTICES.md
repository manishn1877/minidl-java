# Third-party notices

MiniDL is licensed under **MIT OR Apache-2.0** (`LICENSE-MIT`, `LICENSE-APACHE`). This file records what is *not* covered by those licenses and whom MiniDL gives credit to. It was written from an audit of the repository; if you find an error, please open an issue.

## 1. Code and libraries

| Item | Status |
|---|---|
| Third-party Java libraries | **None.** `pom.xml` has no `<dependency>` entries and the source imports only the JDK (`java.*`, `javax.imageio`, `com.sun.net.httpserver`, and the incubating `jdk.incubator.vector` module for the optional SIMD kernel). |
| Third-party code copied into this repository | **None known.** |
| JavaScript, CSS, fonts or images from other sites | **None.** `web/*.html` load nothing from the network; fonts are system fonts. |
| The JDK | Needed to build and run MiniDL but **not distributed** with it (OpenJDK is GPLv2 with the Classpath Exception; that does not apply to MiniDL's own code). |

## 2. Projects that inspired parts of MiniDL (no code copied)

These projects are credited because MiniDL follows their ideas. Their licenses do not apply to MiniDL, because no code from them is included. They are named here as acknowledgements only.

- [`amarlearning/Finger-Detection-and-Tracking`](https://github.com/amarlearning/Finger-Detection-and-Tracking) (Python and OpenCV): palm calibration squares, histogram back-projection, contours, convex hull, convexity defects, farthest point as fingertip, trail. `HandTracker` is a new Java implementation of the same ideas.
- [`sparshsinghal1618/finger-track`](https://github.com/sparshsinghal1618/finger-track) (browser app): Start Camera button, mirror view, HUD, finger-count gestures, drawing in the air, two hands. `web/camera.html` is a new implementation.
- [DJL Serving](https://github.com/deepjavalibrary/djl-serving) (Apache License 2.0): `ModelServer` and `ModelPool` are modelled on the *design* of its Java side (API names such as `/predictions/{name}`, worker pools, batching, Prometheus metrics). No DJL code is included; the analysis is in `docs/DJL-ANALYSIS.md`. If code from DJL Serving is ever copied, its Apache 2.0 notice and any NOTICE file must be added here.
- The safetensors file format (a public format description) and the PyTorch tensor layouts are implemented from their documentation. Well-known algorithms (Andrew's monotone chain convex hull, Kalman filter, Adam, GELU and so on) are implemented from their published descriptions.

## 3. Data sets (downloaded by the user, never distributed here)

`get-mnist.sh`, `get-emnist.sh` and `get-cifar.sh` download MNIST, EMNIST and CIFAR-10 from their original hosts; the text demos read a Tiny Shakespeare file that the user supplies. **Those data sets are not part of this repository and are not under MiniDL's license**; each has its own terms and credit requirements (MNIST: LeCun, Cortes and Burges; EMNIST: Cohen, Afshar, Tapson and van Schaik, derived from NIST Special Database 19; CIFAR-10: Krizhevsky; Tiny Shakespeare: the char-rnn data set by Andrej Karpathy, which contains Shakespeare's public-domain text). Check the terms before redistributing them or using them commercially.

## 4. Trained model files (open question for the maintainer)

The repository contains two small trained models, `mnist-cnn-aug.bin` and `mnist-cnn-aug-int8.bin`, trained on MNIST. They are numbers learned from the data, not copies of it, and the dual license is offered for them like the rest of the repository. The legal effect of a data set's license on a model trained from it is unsettled, and the MNIST page does not state a license; some catalogues label MNIST *Creative Commons Attribution-ShareAlike 3.0*. The maintainer has not resolved this question. Anyone who needs certainty (for example for a commercial product) should train the models themselves with `./train-all.sh` or seek legal advice. Results, logs and plots in `docs/` and `report.html` are measurements produced by MiniDL.

## 5. Contributors and AI assistance

The git history shows the repository owner as the author of all human commits. Some recent commits were prepared with the help of an AI assistant (`Co-Authored-By` trailers) and reviewed and merged by the owner. No external contributor has code in the repository, so the owner is able to offer the dual license without further consent. Future contributions are accepted under the same dual terms (see `CONTRIBUTING.md`).
