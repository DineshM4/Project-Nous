"""Domain errors shared by ingestion, index verification and application boundaries."""


class InvalidProfile(ValueError):
    """The collection settings cannot be combined."""


class InvalidSnapshot(ValueError):
    """Stored content or metadata failed an explicit integrity check."""


class SourceChanged(InvalidSnapshot):
    """An original no longer matches the recorded document."""


class LibraryBusy(ValueError):
    """Another process owns the catalog."""


class ResourceMissing(ValueError):
    """The catalog has no matching collection or document."""


class RetiredEncoder(ValueError):
    """This encoder can no longer be used for builds or searches."""


class AssetsUnavailable(ValueError):
    """An offline model or tokenizer could not be verified."""


class ExtractionFailed(ValueError):
    """The parser could not produce complete, usable evidence."""


class ExtractionTimeout(ExtractionFailed):
    """The extraction exceeded its time budget."""


class ExtractionMemoryLimit(ExtractionFailed):
    """The extraction exceeded the local memory budget."""


class CleanupFailed(ValueError):
    """A committed removal has pending cleanup."""
