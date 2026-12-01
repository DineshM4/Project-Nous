"""
Stubs out the docling package before ingest_papers is imported, so running
the test suite doesn't require installing the (large) real dependency.
DocumentConverter itself is always mocked in the tests anyway.
"""
import sys
import os
import types

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "ingestion"))

docling = types.ModuleType("docling")
docling_document_converter = types.ModuleType("docling.document_converter")
docling_document_converter.DocumentConverter = object

sys.modules.setdefault("docling", docling)
sys.modules.setdefault("docling.document_converter",
                       docling_document_converter)
