"""Read and manage API keys using environment overrides and the OS credential store."""
import os

SERVICE_NAME = "RoadVision"
ENVIRONMENT_KEYS = {
    "roboflow": "ROBOFLOW_API_KEY",
    "carto": "CARTO_API_KEY",
}


def _environment_name(service):
    try:
        return ENVIRONMENT_KEYS[service]
    except KeyError:
        raise ValueError(f"Unknown API service: {service}") from None


def _backend():
    import keyring

    if os.name == "nt":
        from keyring.backends.Windows import WinVaultKeyring
        return WinVaultKeyring()

    backend = keyring.get_keyring()
    if backend.priority <= 0:
        raise RuntimeError("No secure OS credential store is available.")
    return backend


def get_stored_api_key(service):
    environment_name = _environment_name(service)
    return _backend().get_password(SERVICE_NAME, environment_name)


def get_api_key(service):
    environment_name = _environment_name(service)
    return os.environ.get(environment_name) or get_stored_api_key(service)


def save_api_key(service, value):
    environment_name = _environment_name(service)
    if not value.strip():
        raise ValueError("Enter an API key before saving.")
    _backend().set_password(SERVICE_NAME, environment_name, value.strip())


def delete_api_key(service):
    environment_name = _environment_name(service)
    backend = _backend()
    if backend.get_password(SERVICE_NAME, environment_name) is not None:
        backend.delete_password(SERVICE_NAME, environment_name)
