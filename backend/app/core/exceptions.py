class EvidentError(Exception):
    """Base application error."""


class StorageError(EvidentError):
    pass


class ParsingError(EvidentError):
    pass


class PermanentParsingError(ParsingError):
    pass


class TransientProcessingError(EvidentError):
    pass


class EmbeddingError(EvidentError):
    pass
