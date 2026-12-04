# Working on traceTorch

traceTorch is a small PyTorch library for stateful recurrent layers. Preserve its explicit model of time: layers process one timestep and own their states; callers decide sequence boundaries and loss placement.

## Library contracts

- `tt.Layer()` defines independently shaped states and tensor parameters. `tt.snn.Layer(num_features)` adds scalar/per-neuron initialization and owns the positive feature count.
- Built-in layers use the final dimension for features. Keep image layout changes explicit.
- Hidden states are plain tensor attributes, separate from weight checkpoints. Reset for independent sequences; detach to bound history while preserving numerical memory.
- Save only initialized states and load only supplied state paths, including empty snapshots. Strict loading rejects unknown paths. Preserve unspecified live states and finish validation and copying before replacing any state. Standard PyTorch device/dtype conversions also apply to initialized states in registered layers.
- Compilation caches activated parameters, preserves raw parameter identity and temporarily freezes them. Decompilation restores intended learnability. Input-dependent activations cannot be cached as parameters.
- Document equations and reset timing precisely. Comments should explain decisions, not narrate obvious operations.

## Tutorials and examples

- Each example lives under `examples/<name>/`. Its `main.py` runs the complete workflow, its optional `tutorial.ipynb` teaches the same solution, and its local `requirements.txt` covers both. Do not encode lesson order in file or folder names. Update code, notebooks, navigation and meaningful verification together.
- The documentation renders the notebooks directly. Do not maintain another copy of their narration in documentation pages. Use Sphinx `literalinclude` for the small quickstart and other source references where useful.
- Keep example folder names lowercase. After installation, users run their main files directly, such as `python examples/mnist/main.py`. Do not explain Python module discovery as part of normal setup. All examples share `examples/data/`; figures and checkpoints belong inside the example's own folder. Save the learned model in `checkpoints/model.pt` and stream memory separately in `checkpoints/states.pt` where continuation is relevant.
- Notebooks define the model and training procedure they teach; do not import a completed example to bypass the lesson. Example programs must not depend on another example. Importing a program must not download data, train, plot, set seeds or change thread counts.
- Keep the download-free quickstart small and fast on CPU. Practical examples must demonstrate useful learning on tasks where temporal memory matters. Use meaningful training budgets; smaller development runs must be explicit options. Report task results and explain them without reference manifests or hardware/runtime reports.
- Keep timestep loops and state operations visible. Avoid a generic trainer and unmotivated dependencies. Programs use one non-nested tqdm bar per epoch, task-appropriate loss/accuracy/entropy diagnostics, and between-epoch validation predictions or generated text. Programs must not open plotting windows.
- A notebook is an exploratory lesson, not a transcription of main.py. Use small controlled experiments, figures, intermediate predictions and interpretation to motivate the final architecture. Its final model and training behavior agree with the program, but exploratory variants and training budgets can differ.
- Notebook training displays update in place. Saved outputs retain compact learning curves and selected prediction snapshots. Inspect the rendered figures and regenerate execution outputs before publishing. EMA averages trainable model parameters after optimizer updates; evaluate current and averaged weights with separate reset states and select using validation loss.
- Examples showcase how to use the library for experiments. Keep comparisons tied to their stated tasks and protocols. Research papers and broader benchmark studies belong in their own repositories.
- The tasks have distinct purposes: MNIST reveals one pixel per timestep and accumulates an image before final classification; SHD learns temporal features with heterogeneous dynamics and final-only supervision; the custom neuron extends SHD with matrix-shaped histories; language modeling predicts at every timestep with residual temporal-mixing and FFN sublayers. The language notebook compares neuron choices and a causal Transformer with the same surrounding block structure and an explicitly matched training protocol.
- Optional dataset dependencies belong to the examples. Core tests need no network or datasets.
- Teach through small steps: explain the input, introduce the relevant mathematics, show the code, then interpret the observed result. Use figures and observed training behavior in the tutorial itself.
- Use conversational technical English with connected paragraphs. Explain the reasons and connect equations, code and observations rather than presenting a string of short instructions. Define terms and symbols, avoid promotional claims, and do not impose artificial vocabulary or sentence-length limits. Tutorial titles describe the activity, such as "Building a neuron...".
- Present decays directly, using the horizon `1 / (1 - decay)` when a duration helps. Practical models must achieve useful task performance and explain what traceTorch contributes. Select checkpoints and tune settings with validation data; reserve the test split for final evaluation. Include relevant baselines or ablations without claiming superiority beyond the measured comparison. In the language example, initialize each neuron's membrane decay with `torch.rand(num_features)` and detach states after each timestep's update.
- Order the documentation as introduction, installation, quickstart, Understanding traceTorch, and practical tutorials. The quickstart demonstrates a small temporal task without dataset downloads: remembering an initial random value through later zero inputs. Explain that LI provides memory while remaining linear for a fixed decay. Teach saving, hidden-state continuation and compiled evaluation within the practical tasks where they are useful.

## Verification

Use the project's configured Python interpreter. Run `python -m pytest` for library contracts. Keep the core test suite independent of tutorial scripts and optional dataset packages. Build documentation with `python -m sphinx -W --keep-going -b html docs/source docs/build/html`.

Run tests locally before pushing. CI runs the dataset-free core suite on pushes and pull requests, checks CPU compatibility across selected Python/PyTorch versions and operating systems, and verifies the built wheel and source archive. Release publishing must pass the same CI checks first. Keep automatic deployment of the hosted documentation. Practical training and notebook execution remain explicit verification steps.

For changes to example behavior, run the affected documented command on real data and update the corresponding tutorial's observed results. Check tutorial-specific transformations during development rather than adding a second test suite for the lessons. Treat generated docs, caches, downloaded data and checkpoints as build artifacts. Figures included in a tutorial are documentation assets; generate them with the taught workflow. Preserve unrelated working-tree and staged changes.

Run every notebook from a fresh kernel before publishing its saved outputs, and check that the outputs are present in the saved file rather than only the live kernel view. Keep notebook and script model definitions and final training behavior aligned; exploratory cells can differ from the automatic program. Documentation builds display saved notebook outputs and must not run training or download data.
