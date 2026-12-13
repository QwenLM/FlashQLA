# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import os
import subprocess
from setuptools import setup, find_packages

this_dir = os.path.dirname(os.path.abspath(__file__))

rev = os.getenv("QLA_VERSION_SUFFIX", "")
if not rev:
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        rev = "+" + subprocess.check_output(cmd, cwd=this_dir).decode("ascii").rstrip()
    except Exception:
        rev = ""

setup(
    name="flash_qla",
    version="0.1.4" + rev,
    description="FlashQLA: Fused TileLang kernels for Linear Attention",
    long_description=open("README.md", encoding="utf8").read(),
    long_description_content_type="text/markdown",
    packages=find_packages(exclude=["tools", "tools.*"]),
    package_data={
        "": ["coefs/*.csv"],
        "flash_qla.ops.gated_delta_rule.chunk.blackwell_sm120": ["grouped_prepare.cu"],
    },
    license="MIT",
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.8",
        "tilelang>=0.1.12",
    ],
    zip_safe=False,
)
