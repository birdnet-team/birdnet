:bn-layout: wide

birdnet documentation
=====================

.. toctree::
   :hidden:

   get-started
   guides
   deployment
   apps
   reference
   help

.. raw:: html

   <div class="bn-intro">
     <div class="bn-intro-text">
       <p class="bn-label">Documentation</p>
       <p class="bn-display">birdnet</p>
       <p class="bn-lead">Run the BirdNET models from Python: score recordings for
         birds, other animals and other sounds, extract embeddings, and predict the
         species expected at a location and week, on a laptop, a GPU server, a cluster
         or a small device.</p>
       <div class="bn-buttons">
         <a class="bn-btn bn-btn-primary" href="get-started/installation.html"><svg
           class="bn-icon" aria-hidden="true"><use
           href="#bi-download"/></svg>Install</a>
         <a class="bn-btn bn-btn-outline"
           href="get-started/quickstart.html">Quickstart</a>
       </div>
     </div>
     <div class="bn-media">

.. Read from the quickstart's "Analyze a recording": the script and the first rows of
   its output.

.. literalinclude:: get-started/quickstart.rst
   :language: python
   :caption: analyze.py
   :start-at: import birdnet
   :end-at: print(detections
   :dedent: 3

.. literalinclude:: get-started/quickstart.rst
   :language: text
   :caption: First rows of the output
   :start-at: species_name  confidence
   :lines: 1-5
   :dedent: 3

.. raw:: html

     </div>
   </div>

   <div class="bn-band">
     <div class="bn-band-head">
       <p class="bn-label">Get started</p>
       <h2>Install and run a first analysis</h2>
       <p>If your code was written for an earlier release, the
         <a href="get-started/upgrading.html">upgrade notes</a> say what changes for
         it.</p>
     </div>
     <div class="bn-grid bn-grid-4">
       <a class="bn-feature" href="get-started/installation.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-download"/></svg></span>
         <h3>Installation</h3>
         <p>The install commands, the extras that add runtimes, and which backends run
           on each platform and Python version.</p>
       </a>
       <a class="bn-feature" href="get-started/quickstart.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-lightning-charge"/></svg></span>
         <h3>Quickstart</h3>
         <p>Install birdnet, analyze a recording, save the detections and list the
           species expected at a location.</p>
       </a>
       <a class="bn-feature" href="get-started/concepts.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-lightbulb"/></svg></span>
         <h3>How birdnet works</h3>
         <p>Models, backends, segments, scores, results and the processes of an
           analysis.</p>
       </a>
       <a class="bn-feature" href="get-started/choose-a-model.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-cpu"/></svg></span>
         <h3>Choose a model and backend</h3>
         <p>Choose the model, backend, precision and language of a project before you
           write its code.</p>
       </a>
     </div>
   </div>

   <div class="bn-band">
     <div class="bn-band-head">
       <p class="bn-label">Guides</p>
       <h2>From recordings to results</h2>
       <p>From files and folders to scores, species lists, embeddings and exported
         tables.</p>
     </div>
     <div class="bn-grid bn-grid-4">
       <a class="bn-feature" href="guides/analyze-recordings.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-soundwave"/></svg></span>
         <h3>Analyze recordings</h3>
         <p>Which files a call reads, in which order the result lists them, and what
           happens to unreadable files.</p>
       </a>
       <a class="bn-feature" href="guides/large-datasets.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-collection"/></svg></span>
         <h3>Analyze a large dataset</h3>
         <p>One script for thousands of recordings that shows progress, saves each
           file’s detections and resumes after a stop.</p>
       </a>
       <a class="bn-feature" href="guides/results.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-braces"/></svg></span>
         <h3>Work with results</h3>
         <p>Read the result arrays correctly, export them to tables and files, and save
           and reload a result.</p>
       </a>
       <a class="bn-feature" href="guides/scores.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-sliders"/></svg></span>
         <h3>Scores and thresholds</h3>
         <p>What the scores of each model mean, and how thresholds and species lists
           decide which classes a result keeps.</p>
       </a>
       <a class="bn-feature" href="guides/species-lists.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-translate"/></svg></span>
         <h3>Species lists and languages</h3>
         <p>The labels and languages of each model, and how to build a species list
           that matches the labels exactly.</p>
       </a>
       <a class="bn-feature" href="guides/embeddings.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-search"/></svg></span>
         <h3>Embeddings</h3>
         <p>Compute one embedding per segment for clustering, search and training
           classifiers.</p>
       </a>
       <a class="bn-feature" href="guides/geo.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-globe2"/></svg></span>
         <h3>Species by location</h3>
         <p>Predict the species expected at a location and week, for one location or
           many.</p>
       </a>
       <a class="bn-feature" href="guides/custom-classifiers.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-mortarboard"/></svg></span>
         <h3>Custom classifiers</h3>
         <p>Load custom classifier exports, PyTorch and ONNX models and copies of
           official model files.</p>
       </a>
     </div>
   </div>

   <div class="bn-band">
     <div class="bn-band-head">
       <p class="bn-label">Deployment</p>
       <h2>Run at scale</h2>
       <p>The section also shows how to
         <a href="deployment/benchmarking.html">benchmark your hardware</a>, use
         <a href="deployment/mac-gpu.html">the GPU of a Mac</a> (experimental) and
         run on <a href="deployment/edge.html">edge devices</a> such as a
         Raspberry Pi.</p>
     </div>
     <div class="bn-grid bn-grid-4">
       <a class="bn-feature" href="deployment/performance.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-speedometer2"/></svg></span>
         <h3>Throughput and memory</h3>
         <p>How birdnet picks the worker count, and how to size workers, batches and
           producers for a machine.</p>
       </a>
       <a class="bn-feature" href="deployment/gpus.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-gpu-card"/></svg></span>
         <h3>GPUs</h3>
         <p>Install a GPU runtime, run analyses on one or several NVIDIA GPUs or through
           DirectML, and recognize a GPU that cannot be used.</p>
       </a>
       <a class="bn-feature" href="deployment/model-cache.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-cloud-arrow-down"/></svg></span>
         <h3>Model cache and offline use</h3>
         <p>Place the model cache, fill it ahead of time, work offline, share it between
           machines and keep it in CI.</p>
       </a>
       <a class="bn-feature" href="deployment/clusters.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-hdd-stack"/></svg></span>
         <h3>Clusters and containers</h3>
         <p>Find out why a job stopped, size batch jobs for what the scheduler gave
           them, and set up shared memory.</p>
       </a>
     </div>
   </div>

   <div class="bn-band">
     <div class="bn-band-head">
       <p class="bn-label">Build apps</p>
       <h2>From batch scripts to services and GUIs</h2>
     </div>
     <div class="bn-grid bn-grid-4">
       <a class="bn-feature" href="apps/processes.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-layers"/></svg></span>
         <h3>Processes and the main guard</h3>
         <p>Which calls start processes, the main guard and start methods, and what
           a run does on Ctrl+C.</p>
       </a>
       <a class="bn-feature" href="apps/sessions.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-pause-circle"/></svg></span>
         <h3>Sessions</h3>
         <p>Keep the workers and loaded models for many runs, and recover from a failed
           run.</p>
       </a>
       <a class="bn-feature" href="apps/progress.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-bar-chart-line"/></svg></span>
         <h3>Progress and cancellation</h3>
         <p>Drive a progress bar or job monitor with progress updates, and stop a
           running analysis cleanly from any thread.</p>
       </a>
       <a class="bn-feature" href="apps/errors.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-exclamation-triangle"/></svg></span>
         <h3>Error handling</h3>
         <p>Which exception each phase raises, the three shapes of a failed analysis,
           and how to reach the root cause.</p>
       </a>
     </div>
   </div>

   <div class="bn-band">
     <div class="bn-band-head">
       <p class="bn-label">Reference and help</p>
       <h2>Look it up</h2>
     </div>
     <div class="bn-grid bn-grid-4">
       <a class="bn-feature" href="reference/api.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-code-slash"/></svg></span>
         <h3>API reference</h3>
         <p>Every public function, class, type and constant of birdnet, with
           signatures, defaults and the exceptions that each call raises.</p>
       </a>
       <a class="bn-feature" href="reference/support-matrix.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-info-circle"/></svg></span>
         <h3>Support matrix</h3>
         <p>Every combination of model, version, backend and precision that the loaders
           accept, with the runtime it needs and its limits.</p>
       </a>
       <a class="bn-feature" href="help/troubleshooting.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-question-circle"/></svg></span>
         <h3>Troubleshooting</h3>
         <p>The error messages you can meet, grouped by when they occur, each with its
           exception class, its cause and what to do.</p>
       </a>
       <a class="bn-feature" href="help/known-limitations.html">
         <span class="bn-tile"><svg class="bn-icon" aria-hidden="true">
           <use href="#bi-bug"/></svg></span>
         <h3>Known limitations</h3>
         <p>The open problems of this version that make runs fail or hang or results
           wrong, each with its condition, effect and workaround.</p>
       </a>
     </div>
   </div>

About birdnet
-------------

birdnet is the BirdNET team's Python library: it runs the BirdNET models and Perch v2
from your own code. It is developed by the K. Lisa Yang Center for Conservation
Bioacoustics at the Cornell Lab of Ornithology in collaboration with Chemnitz
University of Technology, and `birdnet.cornell.edu <https://birdnet.cornell.edu>`__
describes the project. BirdNET-Analyzer, the program for end users, and birdnetR, the
package for R, are separate projects; the page
:ref:`Questions and answers <faq-related-projects>` explains how they relate to
birdnet.

Errors, questions and feature requests go to birdnet's issue tracker, and security
problems are reported privately, as :doc:`/help/report-a-problem` describes. To contact
the BirdNET team, write to `ccb-birdnet@cornell.edu <mailto:ccb-birdnet@cornell.edu>`__.

Citing birdnet
--------------

Feel free to use birdnet for your acoustic analyses and research. If you do, cite the
BirdNET paper by Kahl et al. (2021) in *Ecological Informatics*. The models page gives
:ref:`its BibTeX entry <models-citing>` and what else a citation names, such as the
birdnet release and the model.

License
-------

The source code of birdnet is licensed under the MIT License (:repo:`LICENSE.md`). The
models come with licenses of their own, which the
:ref:`models page lists <models-licenses>`.

Funding and partners
--------------------

The work of the K. Lisa Yang Center for Conservation Bioacoustics is made possible by
the generosity of K. Lisa Yang to advance innovative conservation technologies to
inspire and inform the conservation of wildlife and habitats.

The development of BirdNET is supported by the German Federal Ministry of Research,
Technology and Space (FKZ 01|S22072), the German Federal Ministry for the Environment,
Climate Action, Nature Conservation and Nuclear Safety (FKZ 67KI31040E), the German
Federal Ministry of Economic Affairs and Energy (FKZ 16KN095550), the Deutsche
Bundesstiftung Umwelt (project 39263/01) and the European Social Fund.

BirdNET is a joint effort of partners from academia and industry. Without these
partnerships, this project would not have been possible.

.. image:: https://tuc.cloud/index.php/s/KSdWfX5CnSRpRgQ/download/box_logos.png
   :alt: The logos of the partners of BirdNET
