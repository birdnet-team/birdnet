# birdnet <a href="https://birdnet-team.github.io/birdnet"><img src="https://github.com/birdnet-team/birdnet/raw/main/docs/_static/logo_birdnet_big.png" align="right" height="139" alt="birdnet documentation" /></a>

[![CI](https://github.com/birdnet-team/birdnet/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/birdnet-team/birdnet/actions/workflows/ci.yml)
[![codecov](https://codecov.io/github/birdnet-team/birdnet/branch/main/graph/badge.svg?token=DZ8LB2Q5I0)](https://codecov.io/github/birdnet-team/birdnet)
[![PyPI](https://img.shields.io/pypi/v/birdnet.svg)](https://pypi.python.org/pypi/birdnet)
![PyPI](https://img.shields.io/pypi/pyversions/birdnet.svg)
[![conda-forge](https://img.shields.io/conda/vn/conda-forge/birdnet.svg)](https://anaconda.org/conda-forge/birdnet)
[![MIT](https://img.shields.io/github/license/birdnet-team/birdnet.svg)](https://github.com/birdnet-team/birdnet/blob/main/LICENSE.md)
[![Support our work](https://img.shields.io/badge/Support%20our%20work-8A2BE2?logo=githubsponsors&logoColor=white)](https://birdnet.cornell.edu/donate)

A Python library for identifying bird species by their sounds.

The library is geared towards providing a robust workflow for ecological data analysis in bioacoustic projects. While it covers essential functionalities, it doesn’t include all the features found in BirdNET-Analyzer, which is available [here](https://github.com/birdnet-team/BirdNET-Analyzer). Some features might only be available in the BirdNET Analyzer and not in this package.

> [!NOTE]
> This project is under active development, so you might encounter changes that could affect your current workflow. We recommend checking for updates regularly.

The package is also available as an R package at: [birdnetR](https://github.com/birdnet-team/birdnetR).

## Features

* 🐦 Extract **classification scores and embeddings** from audio recordings — 6,522 classes (V2.4) or 11,725 classes (V3.0)
* 📍 Predict **species presence** for a given location and time — 6,522 classes (V2.4) or 14,082 species (V3.0)
* 🧠 Utilize your **custom-trained acoustic models** from BirdNET-Analyzer
* ⚙️ Support for both **CPU and GPU** execution (including multiple GPUs at the same time)
* 🚀 **Multiprocessing** support for fast batch analysis of large datasets
* 💾 **Low memory footprint** and small disk space requirements
* 🎵 Support for **various audio file formats** (WAV, FLAC, OGG, MP3, etc.)
* 📊 Export results in **various output file formats** (CSV, Arrow table, Parquet, Numpy, etc.)
* 💻 **Cross-platform**: Windows, macOS, and Linux
* 🌍 Use **multilingual** species names (English, German, French, Spanish, etc.)
* ⬇️ **Auto-download** of all official models
* 🛜 Full **offline usage** using local (custom) model files

*The library is optimized for a minimal memory footprint and maximum scalability, making it suitable for both edge devices and high-performance computing clusters.*

## Speed benchmarks

| Device             | Specs       | Disk | OS      | Real-time factor | Time to predict 1 h |
|--------------------|-------------|------|---------|------------------|---------------------|
| Intel i7 8th Gen   | 4 cores     | NVMe | Windows | 50×              | 72 s                |
| Ryzen 7 3800X      | 8 cores     | NVMe | Linux   | 420×             | 8.5 s               |
| Nvidia Titan RTX   | 24 GB VRAM  | NVMe | Linux   | 2460×            | 1.5 s               |

For more detailed benchmarks, please refer to the [documentation](https://birdnet-team.github.io/birdnet/benchmarking.html).

## Installation

### Instructions

TensorFlow is an optional dependency. The base package ships ONNX Runtime and LiteRT wherever they have wheels (everywhere but Python 3.15 and macOS x86_64 on Python 3.14 for ONNX Runtime; see the footnote for LiteRT), so it runs the V3.0 models out of the box; the TensorFlow-based backends come with the `tf` extra:

```sh
# Base: acoustic 3.0 + geo 3.0 via the onnx backend, 2.4 models via LiteRT
pip install birdnet --user

# TensorFlow: the tf (TFLite) and pb (ProtoBuf) backends, i.e. the 2.4 models with
# default settings, custom classifiers, Perch V2 and geo 3.0 tf
pip install birdnet[tf] --user

# TensorFlow with CUDA (Linux; NVIDIA driver and CUDA need to be installed in advance)
pip install birdnet[and-cuda] --user

# PyTorch backend for the 3.0 models (.pt models)
pip install birdnet[pt] --user
```

| Install | Runtimes | Enables |
| --- | --- | --- |
| `birdnet` | ONNX Runtime, LiteRT* | acoustic 3.0 and geo 3.0 (`onnx`); acoustic 2.4, custom 2.4 classifiers and geo 2.4 (`tf` with `library="litert"`) |
| `birdnet[tf]` | + TensorFlow | `tf` with the default TFLite interpreter and `pb` for all models: acoustic/geo 2.4, acoustic/geo 3.0, custom TFLite/ProtoBuf/Raven classifiers, Perch V2 |
| `birdnet[and-cuda]` | + TensorFlow with CUDA (Linux) | as `[tf]`, plus GPU for the `pb` backends |
| `birdnet[pt]` | + PyTorch | acoustic 3.0 and geo 3.0 (`pt`, CPU/GPU) |
| `birdnet[onnx]` | (compatibility alias) | ONNX Runtime is part of the base install |
| `birdnet[repro]` | exact pinned versions incl. TensorFlow | reproducible results (Python 3.12, CPU) |

\* LiteRT (`ai-edge-litert`) is installed with the base package on Linux, macOS ARM64 and Windows x86_64 for Python 3.11–3.13 (no wheels elsewhere or for Python 3.15; on 3.14 add it with `pip install ai-edge-litert`). It runs the 2.4 `.tflite` models (acoustic 2.4, custom 2.4 classifiers, geo 2.4; pass `library="litert"` to `birdnet.load(..)`) and does not need TensorFlow. Without the `tf` extra, `birdnet.load("acoustic", "2.4", "tf")` raises a `ValueError` naming both options.

```py
import birdnet

if __name__ == "__main__":
  # base install
  model_onnx = birdnet.load("acoustic", "3.0", "onnx")
  predictions_onnx = model_onnx.predict("example/soundscape.wav")

  model_litert = birdnet.load("acoustic", "2.4", "tf", library="litert")
  predictions_litert = model_litert.predict("example/soundscape.wav")

  # birdnet[tf]: the default TFLite interpreter
  model_tflite = birdnet.load("acoustic", "2.4", "tf")
  predictions_tflite = model_tflite.predict("example/soundscape.wav")
```

### conda

The base install is also on [conda-forge](https://anaconda.org/conda-forge/birdnet); the conda package brings `libsndfile` with it:

```sh
conda install -c conda-forge birdnet
```

The runtimes behind the pip extras are separate conda packages, and LiteRT has no conda package, so it is added with pip inside the environment:

| pip | conda |
| --- | --- |
| `birdnet[pt]` | `conda install -c conda-forge pytorch` |
| `birdnet[tf]` | `conda install -c conda-forge tensorflow` on Linux x86_64 and macOS ARM64 (Python 3.11–3.13); elsewhere `pip install tensorflow` inside the environment |
| LiteRT | `pip install ai-edge-litert` inside the environment |

### Platform support and Python versions

The TensorFlow-based backends (`birdnet[tf]`) are limited to the platforms and Python versions TensorFlow ships wheels for:

| Platform | Architecture | ProtoBuf-CPU | ProtoBuf-GPU | TFLite | LiteRT |
| ----------- | ------------ | ---------------- | ---------------- | ---------------- | ---------------- |
| **Linux** | x86_64 | 3.11, 3.12, 3.13, 3.14 | 3.11, 3.12, 3.13, 3.14 | 3.11, 3.12, 3.13, 3.14 | 3.11, 3.12, 3.13 |
| | ARM64 | 3.11, 3.12, 3.13, 3.14 | / | 3.11, 3.12, 3.13, 3.14 | 3.11, 3.12, 3.13 |
| **MacOS** | x86_64 | 3.11, 3.12 | / | 3.11, 3.12 | / |
| | ARM64 | 3.11, 3.12, 3.13, 3.14 | / | 3.11, 3.12, 3.13, 3.14 | 3.11, 3.12, 3.13 |
| **Windows** | x86_64 | 3.11, 3.12, 3.13, 3.14 | / | 3.11, 3.12, 3.13, 3.14 | 3.11, 3.12, 3.13 |
| | ARM64 | / | / | / | / |

For details see the official [TensorFlow](https://www.tensorflow.org/install/pip#package_location) documentation. The base install (`onnx` backend, `pt` extra) has no such restriction beyond ONNX Runtime's and PyTorch's own wheels (ONNX Runtime's last macOS x86_64 build is 1.23.2, with no Python 3.14 wheel, and ONNX Runtime has no Python 3.15 wheels).

#### Python 3.14 and 3.15

TensorFlow publishes wheels for Python 3.14 from 2.22 on, so `birdnet[tf]` installs TensorFlow 2.22 or newer there. One path stays behind: the **geo 3.0** model's `tf` backend needs TensorFlow 2.18 or 2.19, which have wheels for Python 3.12 and older only; on Python 3.13 and 3.14 use `pb`, `onnx` or `pt` for it. LiteRT is not part of the base install on 3.14: add it with `pip install ai-edge-litert` to run the **acoustic 2.4 model**, **custom 2.4 classifiers** and the **geo 2.4 model** via the `tf` backend with `library="litert"`, which does not need TensorFlow.

Python 3.15 has no wheels for ONNX Runtime, LiteRT or TensorFlow, so there the base install brings no model runtime. Install `birdnet[pt]` to run the **acoustic 3.0** and **geo 3.0** models via `pt` (not on macOS x86_64, which has no PyTorch wheels). The 2.4 models, custom 2.4 classifiers and the TensorFlow-only paths, including the Perch model, need Python 3.11–3.14.

If you encounter issues with audio file reading, please ensure that `libsndfile` is installed on your system.

* **Ubuntu/Debian**: `sudo apt-get install libsndfile1`
* **macOS** (using Homebrew): `brew install libsndfile`
* **Windows**: Download and install the precompiled binaries from the [official website](https://github.com/libsndfile/libsndfile/releases/), extract them and add the folder to path.

## Supported operations, precisions and devices

### V2.4

| **Model** | Acoustic | Acoustic | Acoustic | Geo | Geo |
| --- | --- | --- | --- | --- | --- |
| **Backend** | TFLite/<br>LiteRT | ProtoBuf | ProtoBuf<br>Raven* | TFLite/<br>LiteRT | ProtoBuf |
| `predict(..)` | ✅ | ✅ | ✅ | ✅ | ✅ |
| `encode(..)` | ✅ | ✅ | ❌ | ❌ | ❌ |
| **INT8** | CPU | ❌ | ❌ | ❌ | ❌ |
| **FP16** | CPU | ❌ | ❌ | ❌ | ❌ |
| **FP32** | CPU | CPU/GPU | CPU/GPU | CPU | CPU/GPU |

✅ = Supported ❌ = Not supported\
**ProtoBuf Raven is only available for custom acoustic models.*

### V3.0

The V3.0 acoustic and geo models are both available in four backends (TFLite/LiteRT, ProtoBuf, PyTorch and ONNX). ONNX Runtime is part of the base install; TFLite and ProtoBuf require `birdnet[tf]`, and the PyTorch backend requires `birdnet[pt]`.

| **Model** | Acoustic | Acoustic | Acoustic | Acoustic | Geo | Geo | Geo | Geo |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Backend** | TFLite/<br>LiteRT | ProtoBuf | PyTorch | ONNX | TFLite/<br>LiteRT | ProtoBuf | PyTorch | ONNX |
| `predict(..)` | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| `encode(..)` | ✅ | ✅ | ✅ | ✅ | ❌ | ❌ | ❌ | ❌ |
| **INT8** | ❌ | ❌ | ❌ | ❌ | CPU | ❌ | ❌ | ❌ |
| **FP16** | CPU | ❌ | ❌ | CPU/GPU | CPU | ❌ | ❌ | CPU/GPU |
| **FP32** | CPU | CPU/GPU | CPU/GPU | CPU/GPU | CPU | CPU/GPU* | CPU/GPU | CPU/GPU |

✅ = Supported ❌ = Not supported\
**The geo ProtoBuf model runs on a GPU only while TensorFlow's oneDNN optimizations are off: set `TF_ENABLE_ONEDNN_OPTS=0` before TensorFlow is imported ([#167](https://github.com/birdnet-team/birdnet/issues/167)).*

Load a V3.0 model by passing the version and backend, e.g. `birdnet.load("acoustic", "3.0", "onnx")` or `birdnet.load("geo", "3.0", "tf")`.

The acoustic V3.0 `tf` and `pb` exports have a static batch dimension of 1, so `batch_size` above 1 raises a `ValueError` for them (workers still run in parallel); `onnx` and `pt` take any batch size. The official V3.0 SavedModel (`pb`) and ONNX exports return NaN scores for a segment with no variance, such as digital silence.

### Custom classifiers

Classifiers trained with [BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer) load with `birdnet.load_custom`, on the BirdNET 2.4 and the 3.0 base:

```python
import birdnet

if __name__ == "__main__":
  # TFLite export; "auto" reads the base version from the file
  model = birdnet.load_custom("acoustic", "auto", "tf", "CustomClassifier.tflite", "CustomClassifier_Labels.txt")
  predictions = model.predict("example/soundscape.wav")

  # What a file is, without importing TensorFlow into this process
  info = birdnet.inspect_custom_tflite("CustomClassifier.tflite")
  info.version, info.mode, info.n_species  # e.g. ("3.0", "append", 11728)

  # Raven export (SavedModel with the "basic" signature)
  raven = birdnet.load_custom("acoustic", "3.0", "pb", "CustomClassifier", "CustomClassifier/labels/label_names.csv", is_raven=True)
```

| **Export** | TFLite 2.4 | TFLite 3.0 | Raven 2.4 | Raven 3.0 |
| --- | --- | --- | --- | --- |
| `predict(..)` | ✅ | ✅ | ✅ | ✅ |
| `encode(..)` | ✅ | ✅ | ❌ | ❌ |
| Scores | logits, sigmoid applied by birdnet | sigmoid applied in the model | sigmoid applied in the model | sigmoid applied in the model |
| `batch_size > 1` | ✅ | ❌ | ✅ | ❌ |

For exports that apply the sigmoid themselves, a `sigmoid_sensitivity` other than `1.0` is applied on logits recovered from their scores, so it has the same effect as on a 2.4 export, and `apply_sigmoid=False` ignores it as there; `apply_softmax=True` raises a `ValueError`. Detached classifier heads (`*_detached.tflite`, which take embeddings instead of audio) are rejected with a message naming them.

### Perch V2

| **Model** | Acoustic | Geo |
| --- | --- | --- |
| **Backend** | ProtoBuf | ❌ |
| `predict(..)` | ✅ | ❌ |
| `encode(..)` | ✅ | ❌ |
| **INT8** | ❌ | ❌ |
| **FP16** | ❌ | ❌ |
| **FP32** | CPU/GPU | ❌ |

Note: Perch can **not** be run on Intel macOS systems due to compatibility issues with TensorFlow.

## Example usage

The examples use the 2.4 models on the `tf` backend, which needs `pip install birdnet[tf]` (or `library="litert"` on the base install, see [Installation](#installation)).

### Identify species within an audio file

```py
import birdnet

if __name__ == "__main__":
  model = birdnet.load("acoustic", "2.4", "tf")

  predictions = model.predict(
    "example/soundscape.wav",
    # predict only the species from the file
    custom_species_list="example/species_list.txt",
  )

  predictions.to_csv("example/predictions.csv")
```

Audio is analyzed in worker processes, and each of them imports your script again. In a script, the code that calls birdnet therefore has to be under `if __name__ == "__main__":`; code typed into an interactive interpreter needs no guard.

The resulting predictions look like this (excerpt, scores may vary):

|input|start_time|end_time|species_name|confidence|
|---|---|---|---|---|
|/home/.../example/soundscape.wav|00:00:00.00|00:00:03.00|Poecile atricapillus_Black-capped Chickadee|0.814|
|/home/.../example/soundscape.wav|00:00:03.00|00:00:06.00|Poecile atricapillus_Black-capped Chickadee|0.3084|
|/home/.../example/soundscape.wav|00:00:06.00|00:00:09.00|Baeolophus bicolor_Tufted Titmouse|0.1864|
|/home/.../example/soundscape.wav|00:00:09.00|00:00:12.00|Haemorhous mexicanus_House Finch|0.6392|
|/home/.../example/soundscape.wav|00:00:18.00|00:00:21.00|Cyanocitta cristata_Blue Jay|0.4353|
|/home/.../example/soundscape.wav|00:00:21.00|00:00:24.00|Cyanocitta cristata_Blue Jay|0.3291|
|/home/.../example/soundscape.wav|00:00:21.00|00:00:24.00|Haemorhous mexicanus_House Finch|0.1866|
|...|...|...|...|...|

For a more detailed prediction you can take a look at [example/predictions.csv](example/predictions.csv).

### Predict species for a given location and time

```py
import birdnet

model = birdnet.load("geo", "2.4", "tf")

predictions = model.predict(42.5, -76.45, week=4)

predictions.to_csv("example/location.csv")
```

The resulting predictions look like this (excerpt, scores may vary; sorted alphabetically):

| species_name                             | confidence |
|------------------------------------------|------------|
| Acanthis flammea_Common Redpoll          | 0.0442     |
| Accipiter cooperii_Cooper's Hawk         | 0.0812     |
| Agelaius phoeniceus_Red-winged Blackbird | 0.0996     |
| Anas platyrhynchos_Mallard               | 0.4468     |
| Anas rubripes_American Black Duck        | 0.11       |
| ...                                      | ...        |

The full result is at [example/location.csv](example/location.csv).

`predict` loads the model's backend for every call, runs the query and unloads
it again; that load dominates the call. To query several locations or weeks,
open one session and reuse it:

```py
with model.predict_session() as session:
    spring = session.run(42.5, -76.45, week=16)
    autumn = session.run(42.5, -76.45, week=40)
```

### Location of Log File

Each prediction or encoding session writes its own log file to the system temp directory:

* Windows: `C:\Users\{user}\AppData\Local\Temp\birdnet_session_*.log`
* Linux/MacOS: `/tmp/birdnet_session_*.log`

### Environment variables

| Variable | Default | Effect |
| --- | --- | --- |
| `BIRDNET_APP_DATA` | platform app data dir | Where downloaded models, labels and the taxonomy are cached. Set it to a persistent path in ephemeral environments. |
| `BIRDNET_TF_VERBOSE` | `0` | Set to `1` to let TensorFlow's native startup output through. It is hidden by default, because TensorFlow prints its `absl::InitializeLog` warning and oneDNN notice on every import — and every worker process imports it, so one prediction emits dozens of lines. Diagnostics from a *failed* import are always shown, whatever this is set to. |
| `BIRDNET_START_METHOD` | `spawn` | Multiprocessing start method: `spawn`, `forkserver` or `fork`. See the [documentation](https://birdnet-team.github.io/birdnet/general.html) before choosing `fork`. |
| `BIRDNET_OFFLINE` | `0` | Set to `1` to refuse every download: a model, label file or taxonomy that is not cached raises a `ValueError` naming its URL instead of being fetched. Set it on machines without internet access, and in test or CI runs that must fail fast on a missing model. |

## File formats

The audio models support all formats compatible with the SoundFile library (see [here](https://python-soundfile.readthedocs.io/en/0.11.0/#read-write-functions)). This includes, but is not limited to, WAV, FLAC, OGG, and AIFF. The flexibility of supported formats ensures that the models can handle a wide variety of audio input types, making them adaptable to different use cases and environments.

* Supported: AIFC, AIFF, AU, AVR, CAF, FLAC, HTK, IRCAM, MAT4, MAT5, MP3, MPC2K, NIST, OGG, OPUS, PAF, PVF, RAW, RF64, SD2, SDS, SVX, VOC, W64, WAV, WAVEX, WVE, XI
* Not supported at the moment: AAC, M4A, WMA

## Model formats and execution details

Depending on the model version, this project provides up to four model formats: Protobuf/Raven, TFLite, PyTorch and ONNX. All formats are designed to have identical precision up to 2 decimal places, with differences only appearing from the third decimal place onward.

* **TFLite Model** (`tf`): Limited to CPU execution only. Requires `birdnet[tf]` for the default TFLite interpreter; the LiteRT interpreter (`library="litert"`) is part of the base install where wheels exist.
* **ProtoBuf Model** (`pb`): Can be executed on both GPU and CPU. Requires `birdnet[tf]` (`birdnet[and-cuda]` for GPU).
* **PyTorch Model** (`pt`, V3.0 only): Can be executed on both GPU and CPU. Requires `birdnet[pt]`.
* **ONNX Model** (`onnx`, V3.0 only): Can be executed on both GPU and CPU. Part of the base install (CPU build); for GPU replace it with the GPU build after installing, since only one of the two may be installed: `pip uninstall -y onnxruntime onnxruntime-gpu && pip install onnxruntime-gpu` (`pip check` will then report the missing `onnxruntime`, and every later `pip install`/upgrade of `birdnet` puts the CPU build back — redo the swap). Uninstall both even where `onnxruntime-gpu` is already installed: the two builds share one folder, so removing only the CPU build deletes files of the GPU build too. The GPU build has to match the installed CUDA: from 1.27 on, the `onnxruntime-gpu` wheels on PyPI are built for CUDA 13, so on a CUDA 12 system install an earlier release (`pip install "onnxruntime-gpu<1.27"`), see ONNX Runtime's [CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements). Where the GPU build cannot load its GPU libraries, `device="GPU"` raises an error instead of running on the CPU.

Ensure your environment is configured to utilize the appropriate model and available hardware optimally.

## License

* **Source Code**: The source code for this project is licensed under the [MIT License](https://opensource.org/licenses/MIT).
* **Models**: The acoustic model V3.0 is licensed under the [Apache License 2.0](https://github.com/birdnet-team/model-converter/blob/main/MODEL_LICENSE.md) and comes with an [acceptable use policy](https://github.com/birdnet-team/model-converter/blob/main/ACCEPTABLE_USE.md). The other models used in this project are licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Please ensure you review and adhere to the specific license terms provided with each model. Note that educational and research purposes are considered non-commercial use cases.

## Citation

Feel free to use birdnet for your acoustic analyses and research. If you do, please cite as:

```bibtex
@article{kahl2021birdnet,
  title={BirdNET: A deep learning solution for avian diversity monitoring},
  author={Kahl, Stefan and Wood, Connor M and Eibl, Maximilian and Klinck, Holger},
  journal={Ecological Informatics},
  volume={61},
  pages={101236},
  year={2021},
  publisher={Elsevier}
}
```

## Funding

Our work in the K. Lisa Yang Center for Conservation Bioacoustics is made possible by the generosity of K. Lisa Yang to advance innovative conservation technologies to inspire and inform the conservation of wildlife and habitats.

The development of BirdNET is supported by the German Federal Ministry of Research, Technology and Space (FKZ 01|S22072), the German Federal Ministry for the Environment, Climate Action, Nature Conservation and Nuclear Safety (FKZ 67KI31040E), the German Federal Ministry of Economic Affairs and Energy (FKZ 16KN095550), the Deutsche Bundesstiftung Umwelt (project 39263/01) and the European Social Fund.

## Partners

BirdNET is a joint effort of partners from academia and industry.
Without these partnerships, this project would not have been possible.
Thank you!

![Our partners](https://tuc.cloud/index.php/s/KSdWfX5CnSRpRgQ/download/box_logos.png)
