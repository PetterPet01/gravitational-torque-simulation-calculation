"""
dataset_api.py
==============
Internal processing layer for the PhysX Mobility dataset.
Handles indexing, searching, and loading objects.
Not meant to be run directly — imported by select_object.py.
"""

import os
import json
import re
from pathlib import Path


# ---------------------------------------------------------------------------
# Index builder
# ---------------------------------------------------------------------------

def build_index(dataset_dir: str) -> list[dict]:
    """
    Scans the finaljson/ directory and builds a list of object records.
    Each record: { id, name, category, dimension, num_parts }
    """
    finaljson_dir = Path(dataset_dir) / "finaljson"
    if not finaljson_dir.exists():
        raise FileNotFoundError(f"finaljson directory not found at {finaljson_dir}")

    index = []
    for json_file in sorted(finaljson_dir.glob("*.json")):
        object_id = json_file.stem
        try:
            with open(json_file, "r") as f:
                data = json.load(f)
            index.append({
                "id":         object_id,
                "name":       data.get("object_name", "Unknown"),
                "category":   data.get("category", "Unknown"),
                "dimension":  data.get("dimension", "N/A"),
                "num_parts":  len(data.get("parts", [])),
            })
        except (json.JSONDecodeError, OSError):
            # Skip malformed files silently
            pass

    return index


# ---------------------------------------------------------------------------
# Search
# ---------------------------------------------------------------------------

def search_by_name(index: list[dict], query: str) -> list[dict]:
    """
    Case-insensitive substring search across object name and category.
    Returns a list of matching records.
    """
    query_lower = query.lower().strip()
    return [
        rec for rec in index
        if query_lower in rec["name"].lower() or query_lower in rec["category"].lower()
    ]


def get_by_id(index: list[dict], object_id: str) -> dict | None:
    """Return the index record for the given object ID, or None if not found."""
    for rec in index:
        if rec["id"] == object_id:
            return rec
    return None


# ---------------------------------------------------------------------------
# Loader — wraps the main pipeline
# ---------------------------------------------------------------------------

def parse_density(density_str: str) -> float:
    """Convert density string like '1.1 g/cm^3' to kg/m^3."""
    try:
        val = float(density_str.split(" ")[0])
        return val * 1000.0 if "g/cm^3" in density_str else val
    except Exception:
        return 1000.0
