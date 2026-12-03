"""Browser-first internal workbench for EDCA batch operations."""

from .models import BatchRecord, ModelSettings
from .service import WorkbenchService
from .web import serve_workbench

__all__ = ["BatchRecord", "ModelSettings", "WorkbenchService", "serve_workbench"]
