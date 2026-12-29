# RideGym

**Paper:** Zijian Zhao, Yulong Hu, and Sen Li\*, "[RideGym: A Standardized Interface for Real-World Large-Scale Ride-Sharing System](https://arxiv.org/abs/2607.10173)," *Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD 2027)*, San Jose, CA, USA, 2027.

[Paper (arXiv)](https://arxiv.org/abs/2607.10173) · [PyPI (`ride-gym`)](https://pypi.org/project/ride-gym/) · [Zenodo Archive](https://doi.org/10.5281/zenodo.25472892) · [MIT License](LICENSE)

RideGym is an open-source, Gym-like (non-Gym-dependent) multi-agent simulation environment and benchmark for large-scale ride-pooling and order dispatching. It decouples the core simulator (`ride_gym`) from demand datasets, road networks, route planners, and dispatch algorithms so model-based and learning-based methods can be evaluated under identical conditions.

<p align="center">
  <img src="./img/workflow.png" width="560" alt="RideGym workflow" />
</p>

## Installation

Requires Python >= 3.9. The core `ride_gym` package depends only on `numpy`.

**Standalone simulator (PyPI):**

```bash
pip install ride-gym

# Optional extras
pip install 'ride-gym[osmnx]'   # OpenStreetMap road networks
pip install 'ride-gym[data]'    # NYC / DataFrame demand preprocessing
pip install 'ride-gym[viz]'     # Rendering, animations, and analysis plots
pip install 'ride-gym[all]'     # All simulator extras
```

**Research benchmark (from source):**

```bash
git clone https://github.com/RS2002/RideGym.git
cd RideGym
python -m pip install '.[data]' 'torch>=2.5' 'scipy>=1.10' 'shapely>=2'
```

## Simulator (`ride_gym`)

The standalone simulator can be used independently of the benchmark code. Package-level API details and version notes are in [README_PYPI.md](README_PYPI.md).

### Quickstart

```python
from ride_gym import RidePoolEnv
from ride_gym.order_generator import RandomOrderGenerator
from ride_gym.road_network import ManhattanNetwork

order_gen = RandomOrderGenerator(
    area=(0.0, 0.0, 10.0, 10.0),
    horizon=60.0,
    num_orders=10000,
    arrival="poisson",
    max_party_size=3,
)
network = ManhattanNetwork(speed=1.0)

env = RidePoolEnv(
    num_drivers=1000,
    driver_capacity=4,
    dt=1.0,
    horizon=60.0,
    order_timeout=3.0,
    order_generator=order_gen,
    road_network=network,
)

obs, info = env.reset(seed=0)
done = False
while not done:
    actions = {}
    for driver_id, state in obs.items():
        pending = state["pending_orders"]
        actions[driver_id] = {"orders": my_policy(state, pending)}
    obs, rewards, dones, info = env.step(actions)
    done = dones["__all__"]
```

Each vehicle receives a mutually exclusive action dict: `{"orders": [order_id, ...]}` to bid on pending orders, or `{"relocate": target}` (idle vehicles only) to reposition. Observations, rewards, and done flags are keyed by `driver_id`. Bidding on the same order from two vehicles raises `ConflictError`, requiring the upstream dispatcher to produce conflict-free assignments.

### Core Components

| Component | Built-in Implementations | Notes |
| --- | --- | --- |
| Order sources | `RandomOrderGenerator`, `DataFrameOrderGenerator`, `CsvOrderGenerator`, `NYCOrderGenerator`, `MultiWindowNYCOrderGenerator` | Synthetic (`uniform`/`poisson`/`peak`), tabular CSV/DataFrame, or NYC TLC windows. |
| Road networks | `EuclideanNetwork`, `ManhattanNetwork`, `OSMnxNetwork` | Closed-form grids or cached OpenStreetMap graphs with `O(1)` shortest-path lookup. |
| Route planners | `GreedyInsertionPlanner`, custom `RoutesPlanner` | Subclass `RoutesPlanner` and implement `plan(start, task_points, network)` (optionally `plan_with_times`). |
| Rewards | `DefaultRewardFunction`, custom `RewardFunction` | Platform revenue, service-time, and detour terms; subclass for custom objectives. |
| Wrappers & plots | `CentralizedWrapper`, `TrajectoryRecorder`, `render_animation`, `ride_gym.analysis` | Joint-action wrapper, trajectory rendering/animation, and aggregate KPI plots. |

### Optional Extensions

Version `0.2.0+` includes opt-in simulation extensions (disabled by default to preserve baseline behavior):

- **Continuous accounting:** `statistics_granularity="continuous"` records sub-step event timestamps and per-segment empty/occupied distances.
- **Heterogeneous fleets and shifts:** `ExplicitLaborSource`, `CsvLaborSource`, and `ShiftWindow` configure per-vehicle capacity, speed, initial location, stop service times, and availability intervals.
- **Order readiness:** `Order(..., ready_time=...)` delays pickup start until the order becomes ready; supported by `CsvOrderGenerator` and `DataFrameOrderGenerator`.
- **Acceptance and response timing:** `PerDriverAcceptancePolicy` and `Fixed`/`Uniform`/`BetaResponseTimePolicy` model offer rejection and delayed responses.
- **Warm-up and snapshots:** `ride_gym.warmup` (`warmup`, `save_snapshot`, `load_snapshot`) saves and restores episode state as JSON.
- **Network guards:** `OSMnxNetwork(..., max_matrix_bytes=...)` and `ride_gym.region` (`NodeBudget`, `check_coverage`, `require_coverage`) check memory budgets and coordinate snapping coverage.

Verify the simulator and extensions from the repository root:

```bash
python -m examples.optional_features
python -m unittest discover -s tests -v
```

## Benchmark Setup (NYC TLC)

The benchmark evaluates dispatchers on Manhattan ride-pooling episodes built from public [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page).

1. Download raw inputs into `./dataset/`:
   - One month of High-Volume FHV trip records as `./dataset/fhvhv_tripdata_2026-04.parquet` (any month works after adjusting the dates in `ride_gym/data_tools/nyc/build_splits.py`).
   - The NYC Taxi Zone shapefile extracted to `./dataset/taxi_zones/taxi_zones.shp`.

2. Generate the road network and disjoint train/val/test splits under `./data/nyc/`:

```bash
python -m ride_gym.data_tools.nyc.zone_centroids       # -> data/nyc/zone_centroids.csv
python -m ride_gym.data_tools.nyc.build_nyc_network    # -> data/nyc/manhattan.gpickle
python -m ride_gym.data_tools.nyc.build_splits         # -> data/nyc/splits/{manifest.json,train,val,test}
```

Use `python -m ride_gym.data_tools.nyc.preprocess_orders` if you also need a single preprocessed order file (`data/nyc/orders.parquet`). Train, validation, and test splits are partitioned by disjoint calendar days to avoid temporal leakage; edit `TRAIN_DAYS`, `VAL_DAYS`, `TEST_DAYS`, and `DAILY_WINDOW_STARTS` in `ride_gym/data_tools/nyc/build_splits.py` to customize the splits.

## Dispatch Methods

| Method | Module | Paradigm | Entry Point | Configuration |
| --- | --- | --- | --- | --- |
| Model-Based Baselines | `benchmark/baselines.py` | Heuristic / Optimization | `python -m benchmark.run_test` | `--baselines` |
| IDDQN | `iddqn/` | Value-based MARL | `python -m iddqn.train_iddqn` | `TrainConfig` (`net_arch`: `assignment`, `mlp`, `cvnet`) |
| MF-DDQN | `mfddqn/` | Mean-Field MARL | `python -m mfddqn.train_mfddqn` | `MFTrainConfig` |
| BMG-Q | `bmgq/` | Graph-Attention MARL | `python -m bmgq.train_bmgq` | `BMGTrainConfig` |
| KFPO / OSPO | `kfpo/` | Policy Optimization | `python -m kfpo.train` | `kfpo/route.json` or `kfpo/config.json` |
| Triple-BERT | `triple_bert/` | Transformer Actor-Critic | `python -m triple_bert.train` | `triple_bert/config.json` |

All RL trainers save `config.json`, `train_log.csv`, `eval_log.csv`, and `checkpoints/` to their run directory. `IDDQN`, `MF-DDQN`, and `BMG-Q` use Python config dataclasses (either edit the defaults in the trainer module or pass a custom config to `train(cfg)` programmatically, as below); `KFPO` and `Triple-BERT` use JSON configs with CLI flags.

```python
import dataclasses
from benchmark.config import BenchmarkConfig
from iddqn.train_iddqn import TrainConfig, train  # same pattern for mfddqn / bmgq

cfg = TrainConfig(
    num_episodes=500,
    benchmark=dataclasses.replace(BenchmarkConfig(), num_drivers=1000, horizon=60.0),
)
train(cfg)
```

### Model-Based Baselines

Centralized one-shot matchers evaluated directly without training:

- `random_radius`: random feasible assignment among nearby candidate orders.
- `nearest_distance`: greedy assignment by shortest road-network pickup distance.
- `hungarian`: global minimum pickup-distance bipartite matching.
- `gale_shapley`: stable driver-order matching ordered by pickup distance.

```bash
python -m benchmark.run_test \
    --seed 42 \
    --baselines random_radius nearest_distance hungarian gale_shapley \
    --windows 2 10
```

### IDDQN

Independent Double DQN with bipartite matching. Supports three Q-network backbones selected via `TrainConfig.net_arch`: `assignment` (Assignment-Net, default), `mlp`, and `cvnet` (multi-scale spatial grid embeddings).

```bash
python -m iddqn.train_iddqn
```

Configure in `iddqn/train_iddqn.py::TrainConfig`. Saves checkpoints to `iddqn/runs/<run>/checkpoints/iddqn_ep<N>.pt`.

### MF-DDQN

Mean-Field Double DQN conditioning each driver's Q-values on a neighborhood mean action field solved via Hungarian fixed-point iteration.

```bash
python -m mfddqn.train_mfddqn
```

Configure neighborhood aggregation (`neighbour_mode`, `neighbours_k`, `neighbour_radius_km`, `mf_iters`) in `mfddqn/train_mfddqn.py::MFTrainConfig`. Saves checkpoints to `mfddqn/runs/<run>/checkpoints/mfddqn_ep<N>.pt`.

### BMG-Q

Graph-attention value-based MARL that aggregates each driver's top-K nearest neighbors before bipartite matching.

```bash
python -m bmgq.train_bmgq
```

Configure in `bmgq/train_bmgq.py::BMGTrainConfig`. Saves checkpoints to `bmgq/runs/<run>/checkpoints/bmgq_ep<N>.pt`.

### KFPO / OSPO

Two-stage policy optimization using per-vehicle K-forward discounted returns (`--k-strategy`: `ospo`, `fixed:K`, `random`, or `grpo`) with an optional fleet-scale fine-tuning stage.

```bash
# Route-aware preset (supports --decoder logit|probability|adaptive|sample|sequential)
python -m kfpo.train --stage pretrain --config kfpo/route.json \
    --k-strategy ospo --run-dir kfpo/runs/ospo
python -m kfpo.train --stage pretrain --config kfpo/route.json \
    --k-strategy random --run-dir kfpo/runs/kfpo

# Default two-stage preset (kfpo/config.json: stage-1 scorer + stage-2 scale controller)
python -m kfpo.train --stage pretrain --run-dir kfpo/runs/scorer
python -m kfpo.train --stage finetune --run-dir kfpo/runs/scale \
    --checkpoint kfpo/runs/scorer/checkpoints/kfpo_stage1_final.pt
```

Configure via [kfpo/route.json](kfpo/route.json) (saves `checkpoints/kfpo_route_final.pt`; pass `--decoder probability` to both stages for optional route-preset scale tuning) or [kfpo/config.json](kfpo/config.json) (saves `checkpoints/kfpo_stage1_final.pt` and `checkpoints/kfpo_final.pt`). CLI overrides include `--seed`, `--rounds`, `--device`, and `--test`.

### Triple-BERT

Two-stage Transformer actor-critic combining local utility and map pretraining with joint residual Actor-BERT and twin Critic-BERT fine-tuning.

```bash
# Stage 1: local utility and map pretraining
python -m triple_bert.train --stage pretrain --run-dir triple_bert/runs/local

# Stage 2: joint Actor-BERT and Critic-BERT fine-tuning
python -m triple_bert.train --stage finetune --run-dir triple_bert/runs/joint \
    --checkpoint triple_bert/runs/local/checkpoints/triple_bert_best.pt
```

Configure via [triple_bert/config.json](triple_bert/config.json) (overrides: `--epochs`, `--seed`, `--device`, `--test`). To initialize local encoders from a trained IDDQN Assignment-Net checkpoint, pass `--assignment-checkpoint iddqn/runs/<run>/checkpoints/iddqn_ep500.pt` to stage 2. Saves `checkpoints/triple_bert_best.pt` and `checkpoints/triple_bert_final.pt`.

## Evaluation

Use `benchmark.run_test` to compare any combination of model-based baselines and trained RL checkpoints on identical seeded held-out NYC test windows:

```bash
python -m benchmark.run_test \
    --seed 42 \
    --windows 2 10 \
    --splits-dir data/nyc/splits/test \
    --baselines nearest_distance hungarian \
    --rl IDDQN iddqn/runs/<run>/checkpoints/iddqn_ep500.pt \
    --rl MF-DDQN mfddqn/runs/<run>/checkpoints/mfddqn_ep500.pt \
    --rl BMG-Q bmgq/runs/<run>/checkpoints/bmgq_ep500.pt \
    --rl OSPO kfpo/runs/ospo/checkpoints/kfpo_route_final.pt \
    --rl KFPO kfpo/runs/kfpo/checkpoints/kfpo_route_final.pt \
    --rl Triple-BERT triple_bert/runs/joint/checkpoints/triple_bert_final.pt \
    --out-dir results/test
```

Pass `--rl-ckpt CKPT` (repeatable) to infer names from checkpoint filenames, or `--rl NAME CKPT` to set explicit display labels. Run `python -m benchmark.run_test --help` for all options.

## Repository Structure

```text
ride_gym/          Core simulator package (published on PyPI as ride-gym)
  data_tools/      NYC TLC preprocessing and road-network builders
benchmark/         Shared config, episode runner, model-based baselines, and test harness
iddqn/             IDDQN (Assignment-Net / MLP / CV-Net)
mfddqn/            Mean-Field DDQN
bmgq/              BMG-Q (graph-attention MARL)
kfpo/              OSPO and KFPO policy optimization
triple_bert/       Triple-BERT pretraining and joint actor-critic fine-tuning
examples/          Standalone usage examples
tests/             Unit and regression tests
```

## Citation

```bibtex
@inproceedings{zhao2027ridegym,
  author    = {Zijian Zhao and Yulong Hu and Sen Li},
  title     = {RideGym: A Standardized Interface for Real-World Large-Scale Ride-Sharing System},
  booktitle = {Proceedings of the 33rd ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.1 (KDD 2027)},
  year      = {2027},
  location  = {San Jose, CA, USA},
  publisher = {ACM},
  isbn      = {979-8-4007-3134-1/2027/08},
  doi       = {10.1145/3862868.3871534}
}
```

## License

Released under the [MIT License](LICENSE).
