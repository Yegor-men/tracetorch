# Training programs and exploratory tutorials

The quickstart and recurrent cell experiments run on CPU without downloads. The four training examples pair a complete program with a notebook that develops the model through explanations, visualizations and controlled experiments. Local requirements cover both.

After installing traceTorch with `pip install -e .`, install an example's requirements and run its program:

```bash
pip install -r examples/mnist/requirements.txt
python examples/mnist/main.py
```

Use `jupyter lab` or your notebook editor to open the neighboring tutorial. Run it from a fresh kernel to include its experiments and saved outputs. Each notebook defines its own model and training procedure; it does not import a finished program to skip the lesson.

| Example | Temporal question | Experiments in the notebook |
| --- | --- | --- |
| `mnist/` | Can a layer retain an image revealed one pixel at a time? | Image accumulation at different decays, gradient into retention, prediction snapshots, shuffled delivery, short memory and per-step reset |
| `recurrent_cells/` | How can we design a recurrent cell? | Rebuild the GRU gates, compare trajectories and gradients with PyTorch, learn a gated starting state and compare signed traces with LI |
| `shd/` | Can recurrent spiking features distinguish auditory patterns with a label only at the end? | Synapse/membrane response, firing functions, a small timing task, a comparison with GRU and LSTM, and disrupted event order |
| `custom_neuron/` | Can several histories per feature help model auditory timescales? | One versus four histories, matrix state declarations, mixture interventions, real recording responses and restored continuation |
| `alice_language_model/` | Can recurrent temporal blocks predict every next byte? | Feedback timing and gradient paths, hard/smooth firing, matched causal attention blocks, parameter/state size, attention maps and generated continuations |

The two SHD tutorials form a connected example of changing a model's temporal
operator. The first combines an EMA, a LIF and a feedback projection. The second defines matrix-shaped
histories and uses them in the same auditory classification workflow. Their
observations motivate changes to explore in a new experiment. Each comparison
describes the particular model and training protocol it uses.

The recurrent cell lesson also restarts one stream in a batch and verifies
the other two against an uninterrupted run. Each notebook ends with a
compact record of its software versions, main seed and input source. In the
Alice example, compare the digest of the processed corpus when reproducing
the experiment. Passing `--corpus` reads a local file verbatim, so strip the
Gutenberg header and footer first to match the default preprocessing.

The download-free quickstart is a smaller introduction to the interface:

```bash
python examples/quickstart/main.py
python examples/recurrent_cells/main.py
```

## Run the complete models

```bash
python examples/mnist/main.py
python examples/shd/main.py
python examples/custom_neuron/main.py
python examples/alice_language_model/main.py
```

Programs select CUDA when available; use `--device cpu` to select CPU execution. `--help` lists training controls. Defaults use the complete available training split with separate validation data, and the official test split is evaluated after selecting weights. Sample limits and reduced epoch counts are explicit development options.

To change just the temporal operator, use `--kind lif`, `--kind filtered`,
`--kind feedback` (default), `--kind gru` or `--kind lstm` in SHD.
The custom neuron supports `--histories 1` and `--histories 4` (default).
Alice uses `--neuron feedback` by default and also accepts `lif` or `filtered`.
Give comparisons separate checkpoint directories with `--checkpoint`, since the
stream state is written next to the weights. For exploratory comparisons use
the notebook's validation experiments and keep the test split for the final model.

Training uses one non-nested tqdm bar per epoch. Classifiers report cross-entropy, accuracy and predictive entropy, then show textual predictions for fixed validation examples. The language model reports bits per byte, next-byte accuracy and entropy, and generates text between epochs. Programs do not open plotting windows. Notebook training displays update in place and retain one final learning figure, followed by predictions from selected epochs.

Each program maintains an exponential moving average of its parameters after
optimizer updates. `--ema-decay` controls its decay and defaults to `0.995`.
Current and averaged weights are evaluated on validation data; the smallest
validation loss across both sources and all epochs selects the final model.
The selected weights are evaluated on the test split once. Sequence states are
reset and recomputed for each evaluation model.

MNIST delivers a 28 × 28 frame at every step with just one coordinate revealed. Its memory accumulates those frames, and the CNN reads only that accumulated state after step 784. SHD and the custom neuron process auditory event bins through spiking recurrent blocks. The language model predicts after each input and detaches states after every weight update while preserving their numerical context.

## Data and continuation

Downloaded data is shared under `examples/data/`. MNIST's image source and SHD's event recordings are downloaded when needed. The language example preserves the original Project Gutenberg source and licence; `--corpus PATH` selects another uncompressed byte corpus and `--max-bytes` explicitly bounds a development workload.

Each training example writes its validation-selected weights to `checkpoints/model.pt` inside its own folder. That checkpoint also records the selected weight source, EMA decay, architecture configuration, selected epoch and learning history. A `run` entry records the seed, training settings and library versions. The language model also records the corpus digest. The active training weights are saved separately beside their optimizer state. The continuation examples separately write `checkpoints/states.pt` with hidden states, the next-input position and the input needed to reproduce the continuation.

These files support inference and stream continuation. Exact training resumption would also require restoring the data order, scheduler, running average and random number generator states.

For an independent sequence, reset states. To resume an unfinished sequence, load the same weights and its saved states without resetting them. The tutorials demonstrate this distinction and check the remaining outputs against uninterrupted processing.

Generated checkpoints, downloads and documentation builds are build artifacts. Figures in the tutorials are saved notebook outputs. There are no separate versioned measurement manifests.
