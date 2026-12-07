General functionalities
========================

.. image:: _static/birdnet-structure.svg
   :alt: birdnet structure
   :align: center
   
The analysis pipeline processes **recordings** with five logically distinct components:

1. **Producers** – Read the recordings, split them into 3-second segments, group them to batches, and fill the buffer.
2. **Buffer** – An intermediate store that holds batches of 3-second audio segments.
3. **Workers** – Take batches from the buffer and perform inference with the model.
4. **Consumer** – Receives the scores calculated by the *Workers* and writes them to the result array.
5. **Result** – A three-dimensional matrix in which:

   - **Dimension 1** represents the recordings.
   - **Dimension 2** represents the consecutive 3-second segments.
   - **Dimension 3** represents the species covered by the model.
   - Each matrix cell stores the predicted score for a given species in the corresponding segment of the file.

Parallelisation and Resource Management
---------------------------------------

* **Number of Processes** – The numbers of *Producer* and *Worker* processes are configurable. By default, one (1) *Producer* is launched, while the number of *Workers* equals the count of *physical* CPU cores in the system, reduced to what the available memory holds (see below). With a list of devices the default is one *Worker* per entry, and with a Mac's GPU one *Worker*. The default does not know the memory of any other GPU, into which every *Worker* loads the model: pass ``n_workers`` there.
* **Memory** – Every *Worker* is its own process with its own copy of the runtime and the model, so peak memory grows with the worker count. The pipeline plans with ``peak ≈ parent + n_producers × producer + n_workers × (worker + (1 + prefetch_ratio) × slot)``, where a ring ``slot`` is ``batch_size × segment_samples × 4`` bytes of shared memory (576 KB per 3 s segment at 48 kHz) and a *Worker* is its runtime's import plus the model plus one batch of activations: measured on Linux at about 300 MiB for the 2.4 TFLite model, 700 MiB for the 2.4 Protobuf model, 540 MiB for the 3.0 ONNX model, 580 MiB for the 3.0 TFLite model and 1.8 GiB for the 3.0 Protobuf model at ``batch_size=1``, growing by 12–18 MiB per segment of batch where a *Worker* runs the batch as one. The TFLite backends and an ONNX *Worker* with one thread, or with a batch of at least as many segments as it has threads, do not run the batch as one and grow by less than half a ring slot with the batch size (2.4 on TFLite from 305 MiB at ``batch_size=1`` to 317 at 64 and 359 at 256). They are planned with the segments a *Worker* has in the model at the same time, one on TFLite and at most one per thread on ONNX, plus one ring slot. The PyTorch backend on a CPU holds more than is planned for it between 4 and 64 segments per batch, 1.4 GiB for 3.0 at ``batch_size=16`` where 0.9 GiB are planned: pass ``n_workers`` there when memory is short. A half-precision (``fp16``) model holds more than its full-precision one, about 390 MiB for 2.4 and 610 MiB for 3.0 on TFLite, and on Windows TensorFlow's interpreter adds the size of the model file. When ``n_workers`` is omitted the count is the largest that fits 90 % of the memory available to the process, including a cgroup limit, after a reserve of 128 MiB for the parent and, per *Producer*, 128 MiB plus two ring slots for the batch it builds, and the decision is logged at INFO; pass ``n_workers`` to override it.
* **Result** – The parent process holds the result until the run returns: for predictions with the official models 7 bytes (5 with ``half_precision``) for every slot of every segment of every input, where each input counts with the segments of the longest one, or of ``max_audio_duration_min`` when that is longer, and a segment has ``top_k`` slots, or with ``top_k=None`` up to twice as many as the segment with the most detections needs. 50,000 recordings of 15 minutes take 0.5 GiB at the default ``top_k=5``. Embeddings take 5 bytes (3 with ``half_precision``) for every dimension of every segment of every input. The default worker count does not take the size of the result into account.

*Producers* and *Workers* run concurrently: *Producers* preload batches into the buffer, and *Workers* consume those batches for inference.
A *Producer* loads only as much audio as the buffer can hold, keeping RAM usage low because at any moment only the required 3-second segments are in memory.

* **Buffer Size** – By default, the buffer is set to twice the *Worker* count, ensuring that every *Worker* always has a pre-loaded batch to process and thus avoids idle time.
* **Model Backends** – Each worker loads its own instance of the inference model. On the CPU, both **TFLite** and **Protocol Buffers** (Protobuf) models can be used; Protobuf models can optionally run on the GPU.
* **Best Practice for CPU Inference** – For CPU-only execution on Linux, the number of *Worker* processes should not exceed the number of physical cores, as oversubscription typically leads to reduced performance. The batch size does not change the throughput there: the TFLite backends, and the ONNX backend with one thread per *Worker*, run a batch one segment at a time. To save memory, a single ONNX *Worker* (``n_workers=1``) given a batch with at least as many segments as cores runs them in parallel on one copy of the model: from four segments per core on it came within 4 % of a *Worker* per core on the three machines measured (4 % above on a 12-core Linux desktop, level on a MacBook Air M1, 3 to 4 % below on a 12-core Windows laptop), in a sixth to an eighth of the memory. It is not the default. Any ONNX *Worker* with several threads runs its segments this way from the first batch with one for every thread until the session ends, so in a session that is reused a later input of a single segment runs on one thread: 84 ms against 26 ms on that desktop.

Multiprocessing start method
----------------------------

The pipeline creates its processes with the ``spawn`` start method by default on
**all** platforms — it does *not* inherit Linux's platform default of ``fork``.
Forking a process after TensorFlow has started its multi-threaded runtime can
deadlock the child, so a plain ``model.predict(...)`` is safe out of the box
even when TensorFlow is already loaded.

The default can be overridden, in order of precedence:

1. Set the ``BIRDNET_START_METHOD`` environment variable to ``spawn``,
   ``forkserver`` or ``fork``.
2. Fix the method globally in your application **before** using birdnet, e.g.
   ``multiprocessing.set_start_method("fork")`` — an explicitly chosen method
   is always honored.

With ``fork`` (explicit opt-in), workers inherit a model loaded in the parent
process via copy-on-write, which avoids per-worker model loading — but you are
responsible for calling the pipeline before TensorFlow spawns threads, or
accepting the deadlock risk. With ``spawn`` or ``forkserver``, each worker
loads its model itself.

Because the default is ``spawn``, the standard Python rule for scripts applies
on every platform (it always did on macOS and Windows): entry-point code must
be guarded with ``if __name__ == "__main__":``.

TensorFlow startup output
-------------------------

TensorFlow prints a startup banner from native code — the
``absl::InitializeLog`` warning and the oneDNN notice — every time it is
imported. Every worker process imports it, so a single prediction emits dozens
of those lines. birdnet hides them by running the relevant imports with file
descriptor 2 redirected, which is the only level at which native output can be
intercepted: ``logging``, absl's verbosity and ``TF_CPP_MIN_LOG_LEVEL`` all act
above the descriptor and never see these writes.

If the import raises, the captured text is written to stderr, so a broken
TensorFlow installation still reports itself. Otherwise it is emitted on the
``birdnet`` logger at ``DEBUG``. No handler is attached by default, and the
worker processes that load the models have none at all, so that record is in
practice unavailable.

To see warnings that never raise — a CUDA library that could not be loaded,
say, which is why a GPU is silently not used — or to diagnose a crash during
model loading, re-run with ``BIRDNET_TF_VERBOSE=1``.

For a large unattended run, consider setting ``BIRDNET_TF_VERBOSE=1`` from the
start, so the scheduler's log keeps the record. The banner is emitted once per
worker process per session and does not grow with the amount of audio, so a
job over millions of files pays the same handful of lines as a job over one.

Set ``BIRDNET_TF_VERBOSE=1`` to switch the suppression off and get TensorFlow's
startup output unchanged; any value other than ``0`` or the empty string counts
as enabled. The other backends are unaffected, being quiet already.
