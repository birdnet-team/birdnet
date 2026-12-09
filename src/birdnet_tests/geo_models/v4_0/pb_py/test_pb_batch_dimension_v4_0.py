"""The geo v4.0 SavedModel takes one row a call, which max_batch_size() reports."""

import numpy as np
import pytest

from birdnet.geo.models.v4_0.pb import GeoPBBackendFP32V4_0, GeoPBDownloaderV4_0
from birdnet_tests.helper import ensure_tf_2_20_or_skip


@pytest.mark.load_model
def test_the_official_savedmodel_refuses_a_second_row() -> None:
  # TensorFlow 2.16 loads it but cannot run its StableHLO; 2.20 can.
  ensure_tf_2_20_or_skip()
  model_path, species_list = GeoPBDownloaderV4_0.get_model_path_and_labels("en_us")
  backend = GeoPBBackendFP32V4_0(model_path, "CPU", False)
  backend.load()

  one_row = backend.copy_to_device(np.array([[50.83, 12.92, 22.0]], dtype=np.float32))
  scores = backend.copy_from_device(backend.predict(one_row))

  assert scores.shape == (1, len(species_list))
  assert GeoPBBackendFP32V4_0.max_batch_size() == 1
  # A later export that takes a batch can drop the limit.
  two_rows = backend.copy_to_device(np.zeros((2, 3), dtype=np.float32))
  with pytest.raises(Exception, match=r"only accepts input shape \(1, 3\)"):
    backend.predict(two_rows)
