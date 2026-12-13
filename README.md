# birdnet <a href="https://birdnet-team.github.io/birdnet/"><img src="https://github.com/birdnet-team/birdnet/raw/main/docs/_static/logo_birdnet_big.png" align="right" height="139" alt="birdnet documentation" /></a>

[![CI](https://github.com/birdnet-team/birdnet/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/birdnet-team/birdnet/actions/workflows/ci.yml)
[![codecov](https://codecov.io/github/birdnet-team/birdnet/branch/main/graph/badge.svg?token=DZ8LB2Q5I0)](https://codecov.io/github/birdnet-team/birdnet)
[![PyPI](https://img.shields.io/pypi/v/birdnet.svg)](https://pypi.org/project/birdnet/)
[![Python versions](https://img.shields.io/pypi/pyversions/birdnet.svg)](https://pypi.org/project/birdnet/)
[![MIT](https://img.shields.io/github/license/birdnet-team/birdnet.svg)](https://github.com/birdnet-team/birdnet/blob/main/LICENSE.md)
[![Support our work](https://img.shields.io/badge/Support%20our%20work-8A2BE2?logo=githubsponsors&logoColor=white)](https://birdnet.cornell.edu/donate)

birdnet is a Python library that runs the BirdNET models and Perch v2 on audio
recordings: it scores them for birds, other animals and other sounds, and extracts
embeddings.
It also runs the geo model, which predicts the species expected at a location and week.
birdnet is built for batch analyses in bioacoustic projects, from a small device to a
cluster.

For a graphical interface and command-line tools, see
[BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer), which runs its
analyses with this library. An R package is available as
[birdnetR](https://github.com/birdnet-team/birdnetR).

**Documentation: <https://birdnet-team.github.io/birdnet/>**

## Features

* Scores and embeddings for audio files and NumPy arrays, with BirdNET 3.0, BirdNET 2.4
  and Perch v2
* Species expected at a location and week, with the geo models 4.0, 3.0 and 2.4
* Custom classifiers trained with BirdNET-Analyzer
* CPU and GPU execution, with several worker processes and several GPUs at once
* ONNX Runtime, LiteRT, TensorFlow and PyTorch as model runtimes
* Results as NumPy arrays, pandas and Arrow tables, CSV and Parquet files
* Sessions, progress reports and cancellation for applications built on it
* Species names in many languages
* Official models are downloaded on first use; a filled cache works offline
* Linux, macOS and Windows

## Installation

birdnet needs Python 3.11 or newer.

```bash
pip install birdnet
```

The base install runs the BirdNET 3.0 models on ONNX Runtime. Extras add TensorFlow and
PyTorch:

```bash
pip install "birdnet[tf]"        # TensorFlow
pip install "birdnet[and-cuda]"  # TensorFlow, with CUDA on Linux
pip install "birdnet[pt]"        # PyTorch
```

[Installation](https://birdnet-team.github.io/birdnet/stable/get-started/installation.html)
lists the runtimes per platform and Python version.

## Usage

Identify the species in the example recording of this repository:

```python
import birdnet

if __name__ == "__main__":
  model = birdnet.load("acoustic", "3.0", "onnx")
  result = model.predict("example/soundscape.wav")
  detections = result.to_dataframe()
  print(detections[["start_time", "species_name", "confidence"]].head(10))
```

It prints the first ten detections:

```text
   start_time                                 species_name  confidence
0         0.0  Poecile atricapillus_Black-capped Chickadee    0.888569
1         0.0             Haemorhous mexicanus_House Finch    0.423118
2         3.0  Poecile atricapillus_Black-capped Chickadee    0.765182
3         3.0             Haemorhous mexicanus_House Finch    0.241388
4         6.0             Haemorhous mexicanus_House Finch    0.638558
5         6.0               Junco hyemalis_Dark-eyed Junco    0.215964
6         9.0             Haemorhous mexicanus_House Finch    0.814783
7        12.0             Haemorhous mexicanus_House Finch    0.578168
8        12.0               Junco hyemalis_Dark-eyed Junco    0.157026
9        15.0                 Cyanocitta cristata_Blue Jay    0.722240
```

`confidence` is the model's score from 0 to 1, which is not the probability that the
detection is correct. The analysis runs in processes that birdnet starts, and by default
each of them imports your script again, so the code that calls birdnet has to be under
`if __name__ == "__main__":`.

Ask the geo model for the species expected at a location and week. It runs in your own
process, so this script needs no guard:

```python
import birdnet

model = birdnet.load("geo", "3.0", "onnx")
result = model.predict(42.5, -76.45, week=20)
print(result.to_dataframe(sort_by="confidences").head())
species = result.to_set()
print(len(species), "classes expected")
```

The first `load` of a model downloads its files into birdnet's model cache. The folder
[example](https://github.com/birdnet-team/birdnet/tree/main/example) holds both analyses
as scripts that write CSV files, and the files they wrote; run them from the root of the
repository. The
[Quickstart](https://birdnet-team.github.io/birdnet/stable/get-started/quickstart.html)
continues from here.

## Documentation

* [Get started](https://birdnet-team.github.io/birdnet/stable/get-started.html): installation,
  quickstart, how birdnet works, choosing a model and backend, upgrading
* [Guides](https://birdnet-team.github.io/birdnet/stable/guides.html): recordings and large
  datasets, results and scores, species lists, segments, embeddings, the geo model,
  custom classifiers, Perch v2
* [Deployment](https://birdnet-team.github.io/birdnet/stable/deployment.html): throughput and
  memory, benchmarks, GPUs, the model cache and offline use, clusters and small devices
* [Build apps](https://birdnet-team.github.io/birdnet/stable/apps.html): processes, sessions,
  progress and cancellation, downloads, error handling, logging
* [Reference](https://birdnet-team.github.io/birdnet/stable/reference.html): the API, models,
  the support matrix, backends, result formats, environment variables, the
  `birdnet-benchmark` command, the changelog
* [Help](https://birdnet-team.github.io/birdnet/stable/help.html): troubleshooting, questions
  and answers, reporting a problem

## License

* **Source Code**: The source code for this project is licensed under the
  [MIT License](https://opensource.org/licenses/MIT).
* **Models**: The BirdNET 3.0 models, the acoustic model and its geo model, are licensed
  under the [Apache License 2.0](https://github.com/birdnet-team/model-converter/blob/main/MODEL_LICENSE.md)
  and come with an [acceptable use policy](https://github.com/birdnet-team/model-converter/blob/main/ACCEPTABLE_USE.md).
  The geo model 4.0 is licensed under the Apache License 2.0 too, with an acceptable
  use policy, both published with its
  [release](https://github.com/birdnet-team/geomodel/releases/tag/v4.0); its names in
  languages other than English come from the BirdNET+ Taxonomy, whose data is licensed
  under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
  The BirdNET 2.4 models are licensed under the
  [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).
  Perch v2, a model by Google, has its own license:
  [Models](https://birdnet-team.github.io/birdnet/stable/reference/models.html#models-licenses)
  lists the source and license of every model.

Review the license terms of each model before you use it. The BirdNET team considers
educational and research purposes non-commercial use.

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
