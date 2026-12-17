"""Domain errors with user-facing messages."""


class AppError(RuntimeError):
    """Base class for handled application errors."""


class ConfigurationError(AppError):
    """The configured storage/embedding services cannot be used."""


class IngestionError(AppError):
    """A document could not be parsed or indexed."""


class FileTooLargeError(IngestionError):
    """The uploaded file exceeds the configured limit."""


class RetrievalError(AppError):
    """The retrieval pipeline failed."""


class WebSearchError(AppError):
    """The external web search service failed."""


class ModelUnavailableError(AppError):
    """The local chat or embedding model could not be called."""


class NotFoundError(AppError):
    """A requested document or session was not found."""
