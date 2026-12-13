# HipKittens (vendored headers)

| | |
| --- | --- |
| Upstream | https://github.com/HazyResearch/HipKittens |
| Version | commit `aa66af163255c742201f6c2b1dfc81b6cb9b09eb` (2026-12-03) |
| Copied | `include/cdna5` -> `cdna5/`, `include/cdna4` -> `cdna4/`, `LICENSE` |
| License | MIT (`LICENSE`) |
| Local changes | none: both directories are byte-identical to upstream at that commit |

## Usage

Only the Zero GEMM tile includes these headers, through one file per architecture:

- `zero/csrc/gemm/gfx1250/hk.cuh` includes `hipkittens/cdna5/includes.cuh` (gfx1250, MI455X);
- `zero/csrc/gemm/gfx950/hk.cuh` includes `hipkittens/cdna4/includes.cuh` (gfx950, MI355X).

The build puts `zero/third_party` on the include path. The additions Zero needs on top of
HipKittens (e.g. the TDM fill from a tile's own base address) live in those `hk.cuh` files, not
here. Pre-commit and the license check skip this directory (`.pre-commit-config.yaml`,
`tools/check_license.py`) so that it stays identical to upstream.

## Upgrading

1. Check out the new upstream commit and copy `include/cdna5`, `include/cdna4` and `LICENSE` over
   `cdna5/`, `cdna4/` and `LICENSE` here (replace the directories; do not edit files in place).
2. Update the commit in this README and in the comments of `gemm/gfx1250/hk.cuh` and
   `gemm/gfx950/hk.cuh`.
3. Rebuild for both architectures and compare the per-kernel code objects, then run the GEMM and
   collective GEMM tests and benchmarks; a header change can move the main loop's schedule.
