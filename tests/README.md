# Test suite

Install the test dependencies and run from the repository root:

```sh
pip install -e '.[test]'
python -m pytest
```

Run these tests locally before pushing. The CI workflow also runs them for every
push and pull request, and can be started manually from GitHub's Actions tab.
It uses Python 3.9 with PyTorch 2.0 on Ubuntu 24.04, Python 3.12 and 3.14 with
the latest compatible CPU PyTorch on Linux, and Python 3.14 on Windows and macOS.

A separate CI job builds the source archive and wheel, checks their package
metadata, runs the tests against the installed wheel outside the checkout, runs
the download-free quickstart and recurrent cell experiments, and verifies the
tests shipped in the source archive. CUDA cases are skipped on these CPU runners.
Tagged builds check the installed version against the tag and citation file.
The publishing workflow runs CI for the release commit and uploads the same
verified distributions for a published, non-prerelease GitHub release.

The documentation job checks that each tutorial has saved figures, all code
cells ran and no errors or stderr output were saved. It then builds the site
with Sphinx warnings treated as errors.
Tagged revisions get a downloadable HTML artifact. A separate
workflow deploys the main branch to the website. Practical training runs and
notebook execution remain explicit checks during authoring.

## What the tests establish

- `core/test_layer.py` exercises local declarations on `tt.Module`. A learned start receives gradients from every instance. A fixed template stays independent of live memory. Custom transforms and compilation preserve the optimizer's raw parameter.
- `core/test_model.py` builds a tree with nested, shared and unregistered modules. A plain PyTorch module deliberately fails if it receives a traceTorch operation. Checkpoint tests cover empty and partial snapshots and verify that a bad entry cannot leave a half-restored model.
- `test_snn.py` walks through LI, EMA and LIF with independent scalar arithmetic. It checks threshold equality, reset timing, sampled spikes, rejection of broadcastable input mismatches and a custom EMA–LIF composition, and gradient paths through a feedback projection with and without detachment.
- `test_rnn.py` steps a native PyTorch cell separately for each input position. Trajectories and gradients must match the batched wrappers, including when there are multiple leading dimensions.
- `test_autograd.py` checks analytical derivatives across time, detach and reset boundaries, smooth numerical derivatives and the prescribed surrogate gradients.
- `test_integration.py` combines ordinary and recurrent modules in working networks, including layout changes, state and optimizer checkpoints, and compiled evaluation.
- `test_utils.py` checks dimension movement, decay conversions and initialization across parameter ranges and dtypes.

Several tests look for silent changes to an experiment. A shared parameter
must recover its original trainability after the last cache is removed. A
downstream in-place operation must leave future predictions and gradients
unchanged. Each of the six built-ins is checked after an inference prefix
and after selectively restarting one stream in a batch. A 1,000-step impulse
test compares both the trajectory and its input and decay gradients with
the closed form. These checks require only small tensors.

For focused runs:

```sh
python -m pytest tests/core
python -m pytest tests/test_autograd.py
python -m pytest tests/test_snn.py -k threshold
```

Randomness is seeded and restored for each test. Numerical oracle and derivative checks use float64; workflow tests exercise CPU and CUDA explicitly when available. CUDA cases are skipped when unavailable. Tests need no datasets or network access and make no benchmark accuracy or speed claims.

Hard spikes intentionally use a surrogate backward function, so their forward and backward are checked separately. Numerical differentiation of a hard step would not validate that prescribed backward behavior.

All metric-conversion pairs, including half-life, are checked for scalar inputs and tensor inputs on CPU and CUDA when available. Tensor checks cover dtype/device preservation, with analytical gradient checks for half-life conversion in both directions and decay-to-time-constant conversion.
