# Contributing to MiniDL

Thanks for helping. MiniDL is a deep learning library written from scratch in pure Java. Contributions that keep it **small, readable, honest and well tested** are the best ones.

## Project principles

1. **Pure Java.** The library has no dependencies, and no outside machine-learning libraries or Python files belong in the project. Shell scripts and the HTML pages are fine.
2. **Readable mathematics.** The project exists so people can read it. Prefer clear code over clever code and add a short comment when the maths is not obvious.
3. **Test everything new.** A new differentiable layer needs a gradient check; a bug fix needs a regression test.
4. **No compiler warnings.** The code compiles with `-Xlint:all` and the Javadoc with `-Xdoclint:all,-missing` without errors.
5. **Report evidence honestly.** If you report an accuracy or speed number, say how you measured it: dataset, split, settings, one run or many, which machine. Say whether a result is a real measurement, a simulation or a controlled test.

## Quick setup

You need **JDK 17 or newer** (CI tests Java 17 and 21). Maven is optional.

```bash
git clone https://github.com/manishn1877/minidl-java.git
cd minidl-java
./run.sh            # compile, run the whole test suite twice (portable and Vector API kernels), run the demos
```

`./run.sh` is exactly what CI runs. The suite is a plain Java program (`minidl.Tests`, no JUnit); it prints `PASS` / `FAIL` per check and ends with a line such as `332 passed, 0 failed`. A change must leave **0 failed**.

Other useful commands:

```bash
./build-jar.sh                                   # dist/minidl-<version>.jar + sources + javadoc jars (fails on Javadoc errors)
java -jar dist/minidl-1.5.1.jar tests            # run the suite from the jar
mvn test                                         # Maven: compile and run the suite (portable kernels)
mvn verify                                       # Maven: also builds the jars
```

Run the Vector API (SIMD) path by hand:

```bash
mkdir -p out && javac -d out src/minidl/*.java
javac --add-modules jdk.incubator.vector -cp out -d out src-vector/minidl/*.java
java --add-modules jdk.incubator.vector -cp out minidl.Tests
```

## Repository layout

| Path | What is there |
|---|---|
| `src/minidl/` | The whole library, the demos, `Tests.java` and the servers (about 85 classes) |
| `src-vector/minidl/` | Optional SIMD kernel (Java Vector API incubator module) |
| `web/` | `index.html` (handwriting app) and `camera.html` (camera app); served by the Java server and packed into the jar |
| `docs/` | GitHub Pages site: `index.html`, `handwriting.html`, `camera.html`, `report.html`, `img/` (diagrams), `logs/` (recorded training logs) |
| `report.html` | Results dashboard (kept identical to `docs/report.html`) |
| `.github/workflows/ci.yml` | CI: Java 17 and 21, `./run.sh`, `./build-jar.sh`, jar checks |
| `*.sh` | Build, data download and web start scripts |

`docs/handwriting.html` and `docs/camera.html` are generated copies of the `web/` pages (`java -jar dist/minidl-1.5.1.jar site`). Change the page in `web/`, then rebuild the site.

## License of contributions

MiniDL is licensed under **MIT OR Apache-2.0** (see `LICENSE-MIT` and `LICENSE-APACHE`). Unless you explicitly state otherwise, any contribution you intentionally submit for inclusion in MiniDL, as defined in the Apache License 2.0, is dual-licensed as above, without any additional terms or conditions. By opening a pull request you confirm that:

- you wrote the contribution yourself, or you have the right to submit it under these licenses;
- you did not copy code from a project whose license is incompatible with permissive redistribution (for example GPL or AGPL code); if you adapt code from a permissively licensed project, say so in the pull request so its notice can be added to `THIRD-PARTY-NOTICES.md`;
- new source files start with `// SPDX-License-Identifier: MIT OR Apache-2.0` (shell scripts: `# SPDX-...`, HTML: `<!-- SPDX-... -->`).

## Contribution workflow

```mermaid
flowchart TD
    A["Fork and create a focused branch"] --> B["Make a small change"]
    B --> C["Add or update tests in Tests.java"]
    C --> D["Run ./run.sh"]
    D --> E{"0 failed?"}
    E -- "No" --> B
    E -- "Yes" --> F["Review git diff and git diff --check"]
    F --> G["Open a pull request"]
    G --> H["Wait for the Java 17 and 21 CI jobs"]
```

1. Fork the repository and create a branch (`git checkout -b fix/short-description`).
2. Make your change in `src/minidl/` (or `web/`, `docs/`).
3. Add a test in `Tests.java`.
4. Run `./run.sh` and read the whole output.
5. Open a pull request. Say what you changed and why, what you tested and any limitations. A local pass does not replace the CI result.

## Adding a layer

1. Implement `Layer` (`forward`, `backward`, and `params()` if it has weights; `outputShape` for shape inference).
2. Save in `forward` whatever `backward` needs.
3. Work out the derivative on paper, then write `backward`.
4. Add a gradient check (`GradCheck`) on a small model that contains your layer.
5. If it should load from saved files, give it a `spec()` and register it with `ModelIO.register("MyLayer", ...)`.

For a quick experiment you can write only the forward maths with `AutoLayer` (autograd) and compare it against a nudge-and-measure gradient.

## Camera and browser application changes

The camera page captures frames in the browser and sends JPEG images to the local Java server, where `HandTracker` does all the image processing. Keep that separation clear.

- Test the tracker and endpoints with deterministic images (including empty and background-only pictures and rejection cases, not only successful hands).
- Do not describe simulated-browser or drawn-image results as real-webcam accuracy.
- Keep the user feedback when the Java server cannot be reached or the camera is refused.
- Do not weaken the request-size limits, the localhost-only rule, the CORS allow-list or the `X-MiniDL` header requirement on POST.
- Do not describe `HandTracker` as a neural network; it is colour, geometry and background heuristics.

## Documentation and results

- Keep version numbers, commands and test counts consistent with the repository. Test counts are a dated measurement: say `./run.sh` prints the current number rather than hard-coding it in several places.
- Link to the handwriting and camera applications and to `report.html`.
- Do not invent charts, screenshots, test totals or measurements. Dashboard charts must show real recorded values with their exact numbers.
- Label single-run results and machine-dependent timings. Say clearly when something is synthetic, simulated or tested by hand.
- Keep `report.html` and `docs/report.html` byte-identical (`cmp report.html docs/report.html`).
- Check that local links and images resolve, and that SVG and HTML files are well-formed.
- GitHub README pages follow each visitor's theme, so diagrams in the README carry their own dark background.

## Pull request checklist

- [ ] Focused diff with a clear purpose.
- [ ] Tests cover the new behaviour or the regression, and `./run.sh` shows 0 failed.
- [ ] Java 17 and Java 21 CI jobs pass.
- [ ] Documentation and examples are updated, with method and limits for any measured result.
- [ ] No generated files, credentials, datasets, model files or unrelated changes added.
- [ ] `git diff --check` is clean.

## Good first contributions

Look for issues labelled `good first issue`: a new activation or loss, extra deterministic tests, clearer error messages, a Dockerfile for the web demo, or documentation improvements.

## Reporting a bug

Open an issue with what you ran, what you expected, what happened, your Java version (`java -version`), your operating system, the full error output and whether you used the Vector API flag. For camera problems add the browser, camera permission status, whether the Java server was running, the lighting and background, and whether background learning was used.

## Code of conduct

Be kind, patient and constructive. Everyone here is learning.
