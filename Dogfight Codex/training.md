# Reproducing the arcade training runs

Run in this directory with Python, NumPy, Gymnasium, PyTorch and the frozen game on the import path. Create `data`, `checkpoints`, `logs` and `weights` if starting fresh. The trainer used CUDA for sequence fitting and CPU pools of four for game rollouts. Each command below can run sequentially. GPU kernels and library versions can change the exact fitted weights.

```powershell
$env:PYTHONPATH = ".."
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python collect.py base 92 10000
python collect.py more 144 15000
python learn.py bc - 3000 base more
python collect.py agg 80 20000 checkpoints/bc.npz checkpoints/bc.npz
python learn.py dag checkpoints/bc.npz 2500 base more agg
python league.py checkpoints/dag.npz es 150 33000
python search.py checkpoints/dag.npz cem 65 41000 checkpoints/bc.npz
python search.py checkpoints/es150.npz elite 85 60000 checkpoints/dag.npz checkpoints/bc.npz checkpoints/cem20.npz
python league.py checkpoints/cem65.npz refined 120 71000
```

The demonstration policy in `demo.py` is confined to training. The data collector perturbs demonstrations and samples the game's fire action. It labels trigger examples using camera visibility, alignment, and successful tags recorded by the arena. The second collection pass mixes student actions at 50%, 80%, or 100% with the demonstrator and adds the frozen first student as a fourth opponent. The learner fits all layers by backpropagation over 80-step windows with 20 steps of burn-in away from episode starts. AdamW minimizes a weighted error over all four outputs.

The two evolutionary methods evaluate actual game returns with common seeds for competing candidates. Fitness rewards early tags and wins and penalizes incoming tags, losses and excess shots. The ES runs use eight mirrored directions per generation and three games per candidate. The cross-entropy runs use 20 candidates and five games each, estimating a distribution over changes to the neural weight matrices and biases from six elites. Both methods add successful training stages to the pool of opponents at fixed intervals. The short training clocks emphasize the opening exchange. Final evaluation uses the standard 45-second limit.

The submission needs only `fighter_submission.py` and its sibling `weights/fighter.npz`. The games never import the trainer through the submission. Checkpoints are NumPy archives, with separate input and recurrent matrices in reset, update, candidate order. The training loss maps throttle and fire into the symmetric output space. Inference returns them to the game's unit interval.

