# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

"""Minimal local filesystem I/O used by the native model utilities."""
from contextlib import contextmanager
from pathlib import Path
import json, pickle, shutil

def _path(path):
    if "://" in str(path):raise ValueError("Only local filesystem paths are supported")
    return Path(path)

def get(path,backend_args=None):return _path(path).read_bytes()
def get_text(path,encoding="utf-8",backend_args=None):return _path(path).read_text(encoding=encoding)
def exists(path,backend_args=None):return _path(path).exists()
def isfile(path,backend_args=None):return _path(path).is_file()
def isdir(path,backend_args=None):return _path(path).is_dir()
def join_path(path,*parts,backend_args=None):return str(_path(path).joinpath(*parts))
def put(value,path,backend_args=None):
    p=_path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(value)
def put_text(value,path,encoding="utf-8",backend_args=None):
    p=_path(path);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(value,encoding=encoding)
def list_dir_or_file(path,list_dir=True,list_file=True,suffix=None,recursive=False,backend_args=None):
    root=_path(path)
    for p in sorted(root.rglob("*") if recursive else root.iterdir()):
        if (p.is_dir() and list_dir) or (p.is_file() and list_file and (suffix is None or str(p).endswith(suffix))):
            yield str(p.relative_to(root))
@contextmanager
def get_local_path(path,backend_args=None):yield str(_path(path))
def load(path,backend_args=None,**kwargs):
    import torch
    p=_path(path)
    if p.suffix==".json":return json.loads(p.read_text())
    if p.suffix in (".pth",".pt"):return torch.load(p,**kwargs)
    if p.suffix in (".yaml",".yml"):
        import yaml
        return yaml.safe_load(p.read_text())
    raise ValueError("Unsupported local file extension: "+p.suffix)
def dump(value,path,backend_args=None):
    p=_path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if p.suffix==".json":p.write_text(json.dumps(value));return
    if p.suffix in (".yaml",".yml"):
        import yaml
        p.write_text(yaml.safe_dump(value));return
    raise ValueError("Unsupported local file extension: "+p.suffix)
def copyfile_from_local(src,dst,backend_args=None):
    p=_path(dst);p.parent.mkdir(parents=True,exist_ok=True);return shutil.copyfile(_path(src),p)
