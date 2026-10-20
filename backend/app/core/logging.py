import logging
import sys

from app.core.config import get_settings, validate_settings


def setup_logging() -> None:
    s = get_settings()
    validate_settings(s)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(logging.INFO if not s.environment == "test" else logging.WARNING)
    # Redact anything that smells like a credential from logged messages.
    class _RedactFilter(logging.Filter):
        SENSITIVE = ("api_key", "password", "secret", "token", "authorization")

        def filter(self, record: logging.LogRecord) -> bool:
            msg = record.getMessage()
            low = msg.lower()
            for word in self.SENSITIVE:
                if word in low:
                    record.msg = "[redacted: contains credential-like content]"
                    record.args = None
                    break
            return True

    handler.addFilter(_RedactFilter())
