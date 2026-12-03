"""Domain-specific exceptions with actionable messages."""


class EdcaError(Exception):
    """Base class for expected EDCA failures."""


class ReaderDetectionError(EdcaError):
    """Raised when no reader can safely identify a source."""


class ReaderError(EdcaError):
    """Raised when a source matches a reader but cannot be parsed."""


class ProfileError(EdcaError):
    """Raised when a profile is invalid or incompatible with a reader."""


class IngestionError(EdcaError):
    """Raised when normalization or manifest writing fails."""


class QualityError(EdcaError):
    """Raised when a quality rule set or assessment cannot be completed."""


class AgentError(EdcaError):
    """Raised when semantic curation cannot be loaded, routed or persisted."""


class ReviewError(EdcaError):
    """Raised when a review action is invalid or cannot be persisted."""


class ExportError(EdcaError):
    """Raised when an export is ineligible or cannot be produced safely."""


class WorkbenchError(EdcaError):
    """Raised when an internal workbench operation is unsafe or invalid."""
