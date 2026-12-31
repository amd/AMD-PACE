# ******************************************************************************
# Copyright (c) 2026 Advanced Micro Devices, Inc.
# All rights reserved.
# Portions of this file consist of AI-generated content
# ******************************************************************************

# DO NOT REMOVE THIS LINE
# This import is necessary to ensure that the backend modules are loaded
# when the package is imported. The backend modules are responsible for
# registering the appropriate backend implementations for the operations
# defined in the pace.ops module.
from . import imbps, onednn, avx512, native, tpp, aocldlp, custom  # noqa: F401
