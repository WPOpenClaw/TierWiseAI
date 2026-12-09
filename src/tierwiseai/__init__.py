"""TierWiseAI: hardware-aware MoE placement for llama.cpp.

This is an alpha release. Cost-model timings are estimates. Live GPU behavior
on the target machine has not been measured by this package.
"""

__version__ = "0.3.0a1"

# Release b13104. Patches apply here with no offset. See patches/llama.cpp/UPSTREAM_REF.
LLAMA_CPP_REV = "60caf033b86575d49e4f8455c4f793d60fab9217"
LLAMA_CPP_TAG = "b13104"
