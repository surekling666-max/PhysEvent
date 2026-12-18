# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1
"""Local checkpoint resolver used by native optional weight loaders."""
from pathlib import Path

def sanitize_uri(path):
    if "://" in str(path):raise ValueError("Expected a local checkpoint path")
    return str(Path(path))
def download_checkpoint(path,*args,**kwargs):
    path=sanitize_uri(path)
    if not Path(path).exists():raise FileNotFoundError(path)
    return path

download_checkpoint_v2=download_checkpoint
