# SPDX-License-Identifier: GPL-3.0-only
# Adapted from scDeepSort (https://github.com/ZJUFanLab/scDeepSort).
# Modified for the SAMNet comparison on 2026-12-27. See README.md and LICENSE
# in third_party/scdeepsort for the changes and full GPL-3.0 terms.

# Expose the external and built-in data loaders.
from .preprocess import load_data
from .preprocess_internal import load_data_internal
