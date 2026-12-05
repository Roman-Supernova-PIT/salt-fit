"""SALT light-curve fits of Roman supernovae with sncosmo."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("salt-fit")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0.0.0"
