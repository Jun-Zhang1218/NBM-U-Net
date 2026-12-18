# Third-party notices

The supporting 3D U-Net implementation is derived from [wolny/pytorch-3dunet](https://github.com/wolny/pytorch-3dunet). The original MIT notice applies to the included upstream material. [Upstream license copy](pytorch3dunet/LICENSE).

The Thebe evaluator builds a separately obtained revision of [Britefury/py-bsds500](https://github.com/Britefury/py-bsds500), which binds the [Berkeley BSDS matching code](https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/resources.html). The upstream Python setup declares MIT. Several native files carry GNU GPL version 2 or later notices from David R. Martin. The pinned upstream archive and original headers are kept in the local build folder. The repository contains the build recipe and frozen settings, with upstream BSDS files acquired separately at build time.

PyTorch, NumPy, SciPy, PyYAML, h5py and OpenCV are separate dependencies installed from their maintainers' packages. Their license notices remain in those packages.

The original NBM-U-Net code is released under the [MIT License](LICENSE).

