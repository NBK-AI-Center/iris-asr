"""Every file in src/ has a name from the layout below.

A new kind of file needs a line here first, and that line needs a decision (ADR).
"""

import re

from tests.conftest import ROOT

ALLOWED = [
    r"(.+/)?__init__\.py",
    r"main\.py",
    r"worker\.py",
    r"cluster\.py",  # ADR 0025
    r"api/(auth|codes|headers|health|limits|observability|problems|schemas)\.py",
    r"api/v\d+/[a-z_]+/(http|service|codes|workflows|activities)\.py",
    r"api/v\d+/[a-z_]+/schemas/(request|response)\.py",
    r"rpc/[a-z_]+/(rpc|service|codes)\.py",
    r"clients/[a-z_]+/(client|schemas)\.py",
    # The model and the tools around it: ADR 0003, 0012 (decoding), 0013 (intake),
    # 0020 (latency), 0023 (encoder, kernels, search), 0024 (convolution).
    r"inference/(audio|batching|convolution|decoding|encoder|engine|intake)\.py",
    r"inference/(kernels|loader|search|segmentation|transcript)\.py",
    r"inference/kernels\.cu",
    r"cli/(transcribe|compare|latency|manifest)\.py",
    r"(models|repositories|settings|utils)/[a-z_]+\.py",
    r"migrations/(env\.py|script\.py\.mako)",
    r"migrations/versions/\d{4}_[a-z0-9_]+\.py",
]


def test_every_file_has_a_name_from_the_layout():
    package = ROOT / "src" / "asr"
    files = [
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    ]

    strangers = [f for f in files if not any(re.fullmatch(p, f) for p in ALLOWED)]

    assert files
    assert strangers == []
