class AppError(Exception):
    """An expected error that can safely be explained to the person using the app."""

    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code
