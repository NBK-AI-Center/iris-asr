"""Error codes of transcriptions. A published code is never renamed or removed."""

from asr.api.codes import DomainError


class LanguageUnknown(DomainError):
    """The model knows no such language tag."""

    status = 400
    code = "asr.LANGUAGE_UNKNOWN"


class AudioUnsupported(DomainError):
    """The first bytes are not of WAV, MP3, OGG, FLAC, MP4 (M4A) or WebM."""

    status = 415
    code = "asr.AUDIO_UNSUPPORTED"


class AudioTooLong(DomainError):
    """The record is longer than the limit; params.maxSeconds names it."""

    status = 413
    code = "asr.AUDIO_TOO_LONG"


class AudioUnreadable(DomainError):
    """The file has the right first bytes, but its audio cannot be decoded."""

    status = 422
    code = "asr.AUDIO_UNREADABLE"


class FileInfected(DomainError):
    """The antivirus found a signature. The service has none since ADR 0016 and never
    answers so; the code stays, as every published code does."""

    status = 422
    code = "asr.FILE_INFECTED"
