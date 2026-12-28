from core.config import Settings

from .base import Connector, ConnectorError


def get_connector(settings: Settings) -> Connector:
    if settings.connector == "local":
        from .local_folder import LocalFolder
        return LocalFolder(settings.path(settings.local_folder))
    if settings.connector == "gdrive":
        from .google_drive import GoogleDrive, load_credentials
        return GoogleDrive(load_credentials(settings), settings.drive_folder_id, settings.max_file_mb)
    raise ConnectorError(f"Unknown CONNECTOR: {settings.connector}. Use gdrive or local.")
