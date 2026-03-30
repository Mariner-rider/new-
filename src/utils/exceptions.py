class PipelineError(Exception):
    """Base exception for predictable pipeline failures."""


class DataValidationError(PipelineError):
    """Raised when dataset or annotation contract is violated."""
