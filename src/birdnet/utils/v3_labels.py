"""The localized label generation shared by the V3.0 models and the geo V4.0 model.

Each builds one ``<lang>.txt`` per language and records the result in a manifest.
A model supplies its inputs, its setup lock, how it parses its label file and
where each language's names come from: a geo model joins its label file to a
taxonomy (see the module docstrings of ``birdnet/utils/taxonomy_v3.py`` and
``birdnet/utils/taxonomy_v4.py``), the acoustic model's label file carries the
names itself.
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar

from birdnet.utils.filesystem import directory_lock, lock_heartbeat, write_text_atomic
from birdnet.utils.label_manifest import (
  LabelInput,
  ensure_artifact,
  get_manifest_path,
  labels_up_to_date,
  record_generation,
)

_LOCK_HEARTBEAT_S = 30.0


class V3LabelDownloaderBase:
  _generator_name: ClassVar[str]
  _generation_version: ClassVar[int]

  @classmethod
  def _get_lang_dir(cls) -> Path:
    raise NotImplementedError

  @classmethod
  def _labels_input(cls) -> LabelInput:
    raise NotImplementedError

  @classmethod
  def _taxonomy_input(cls) -> LabelInput:
    raise NotImplementedError

  @classmethod
  def _ensure_taxonomy(cls) -> None:
    raise NotImplementedError

  @classmethod
  def _languages(cls) -> dict[str, str]:
    raise NotImplementedError

  @classmethod
  def _fallback_columns(cls) -> dict[str, str]:
    """Per language, the column read where its own is empty, before English."""
    return {}

  @classmethod
  def _labels_lock_dir(cls) -> Path:
    raise NotImplementedError

  @classmethod
  def _legacy_labels_path(cls) -> Path | None:
    raise NotImplementedError

  @classmethod
  def _display_name(cls) -> str:
    raise NotImplementedError

  @classmethod
  def _parse_labels(cls, labels_raw: bytes) -> list[tuple[str, str, str]]:
    """``(join_key, sci_name, en_us_name)`` per species, in label-file order."""
    raise NotImplementedError

  @classmethod
  def _index_taxonomy(
    cls, taxonomy_raw: bytes, species: list[tuple[str, str, str]]
  ) -> dict[str, dict[str, str]]:
    """Taxonomy rows by the join key ``_parse_labels`` puts first."""
    raise NotImplementedError

  @classmethod
  def _index_names(
    cls, read_bytes: dict[str, bytes], species: list[tuple[str, str, str]]
  ) -> dict[str, dict[str, str]]:
    """Rows holding the language columns, by the join key of ``_parse_labels``.

    `read_bytes` holds the bytes of every input in ``_manifest_inputs``.
    """
    return cls._index_taxonomy(read_bytes["taxonomy"], species)

  @classmethod
  def _manifest_inputs(cls) -> dict[str, LabelInput]:
    return {"labels": cls._labels_input(), "taxonomy": cls._taxonomy_input()}

  @classmethod
  def _check_labels_available(cls) -> bool:
    return labels_up_to_date(
      cls._get_lang_dir(),
      generator=cls._generator_name,
      generator_version=cls._generation_version,
      inputs=cls._manifest_inputs(),
      languages=cls._languages(),
    )

  @classmethod
  def ensure_labels_available(cls) -> None:
    # Checked before the lock: a current cache then needs no write at all, which
    # keeps read-only and pre-populated app data directories usable.
    if cls._check_labels_available():
      return

    name = cls._display_name()
    lock_dir = cls._labels_lock_dir()
    with (
      directory_lock(lock_dir, f"{name} label setup"),
      # The downloads in here can outlast the timeout of a process that waits.
      lock_heartbeat(lock_dir, interval_s=_LOCK_HEARTBEAT_S),
    ):
      if cls._check_labels_available():
        return

      ensure_artifact(
        cls._labels_input(),
        f"Downloading {name} labels",
        legacy_path=cls._legacy_labels_path(),
      )
      cls._ensure_taxonomy()

      cls._generate_lang_files()

      # The inputs were just verified by digest, so this can only fail if
      # generation itself is wrong. Raising beats silently regenerating on every
      # later load while serving names nobody checked.
      if not cls._check_labels_available():
        raise RuntimeError(
          f"The {name} label files could not be generated from verified "
          f"inputs. Remove {cls._get_lang_dir()} and try again; if this "
          "persists it is a bug in birdnet."
        )

  @classmethod
  def _generate_lang_files(cls) -> None:
    lang_dir = cls._get_lang_dir()
    lang_dir.mkdir(parents=True, exist_ok=True)
    # Dropped first: an interrupted run then leaves a directory that visibly
    # fails verification rather than one still vouched for by the old record.
    get_manifest_path(lang_dir).unlink(missing_ok=True)

    # Read once and hash *these* bytes, so the manifest records what was really
    # used rather than what the constants say should have been there.
    inputs = cls._manifest_inputs()
    # Read via the same LabelInput the manifest records, so the digest can
    # never describe a file other than the one that was parsed.
    read_bytes = {name: declared.path.read_bytes() for name, declared in inputs.items()}

    species = cls._parse_labels(read_bytes["labels"])
    names = cls._index_names(read_bytes, species)

    # Shared by every model: changing the fallback or the line format means
    # bumping each model's _GENERATION_VERSION.
    languages = cls._languages()
    fallback_columns = cls._fallback_columns()
    written: list[Path] = []
    for lang, col in languages.items():
      lang_file = lang_dir / f"{lang}.txt"
      fallback_col = fallback_columns.get(lang)
      lines: list[str] = []
      for key, sci_name, en_us_name in species:
        row = names.get(key, {})
        localized_name = row.get(col, "").strip()
        if not localized_name and fallback_col is not None:
          localized_name = row.get(fallback_col, "").strip()
        lines.append(f"{sci_name}_{localized_name or en_us_name}")
      write_text_atomic(lang_file, "\n".join(lines), encoding="utf-8")
      written.append(lang_file)

    record_generation(
      lang_dir,
      generator=cls._generator_name,
      generator_version=cls._generation_version,
      declared_inputs=inputs,
      read_bytes=read_bytes,
      languages=languages,
      lang_files=written,
      stats={"n_entries": len(species)},
    )

  @classmethod
  def get_lang_file(cls, lang: str) -> Path:
    return cls._get_lang_dir() / f"{lang}.txt"
