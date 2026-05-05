# Neuro-Symbolic Drive: Rule-Grounded Faithful Reasoning for Driving VLAs

<!-- Paper and authors will be added upon publication -->
<!-- > [**Neuro-Symbolic Drive: Rule-Grounded Faithful Reasoning for Driving VLAs**]()   -->
<!-- > Authors — Institution -->

---

## Overview

Driving VLA models incorporating Chain-of-Thought (CoT) reasoning are attractive because they leverage pretrained VLM representations and expose intermediate decisions in natural language — yet current rationales often lack the step-by-step decision semantics needed to keep the rationale causally connected to the planned motion.

We introduce **Neuro-Symbolic Drive**, a neuro-symbolic driving framework that supervises a driving VLA with **rule-grounded reasoning traces** extracted directly from classical rule-based planners. Our key observation is that rule-based planners are symbolic AI systems that already function as executable reasoning engines: they reason about active safety constraints, search over candidate maneuvers, and select a final trajectory.

We instrument these planners in simulation to capture both the executed trajectory and the internal decision trace at each rule-evaluation step. Each trace is serialized into structured rule-grounded reasoning and paired with the trajectory to fine-tune **Qwen2.5-VL-7B** as a driving VLA. Because these traces are derived directly from the planner states that determine the action, they ensure reasoning is structurally coupled to motion generation **by construction**, rather than by post-hoc alignment.

Neuro-Symbolic Drive thus converts neuro-symbolic planning logic into structured supervision, ensuring generated reasoning is behaviorally grounded rather than a post-hoc narrative.

> **This repository** covers the reasoning trace extraction pipeline only. The VLA training code will be released in a separate repository (reference to be added upon acceptance).
>
> **Status:** Work in progress. All source code will be made publicly available upon acceptance.

---

## Method

<p align="center">
  <img src="docs/method.png" width="800px" alt="Neuro-Symbolic Drive pipeline"/>
</p>

**Pipeline overview:**
1. **Trace extraction** — Instrument rule-based planners (PDM family) in nuPlan simulation to capture internal decision traces at each rule-evaluation step alongside the executed trajectory.
2. **Reasoning serialization** — Convert raw planner states (active constraints, candidate maneuvers, selected action) into structured, natural-language rule-grounded reasoning chains.
3. **VLA fine-tuning** — Pair each reasoning trace with the corresponding trajectory to fine-tune a driving VLA, ensuring the generated rationale is structurally coupled to motion by construction.

---

## Repository Structure

This repository is adapted from [nuplan-devkit](https://github.com/motional/nuplan-devkit) and integrates two third-party extensions as vendored submodules:

```
nuplan-reasoning/                  - Reasoning trace extraction (this repo)
├── nuplan/                        - Core nuPlan devkit (simulation, training, evaluation)
│   ├── common/                    - Shared utilities
│   ├── database/                  - Dataset loading and map APIs
│   ├── planning/                  - Planning framework + our reasoning pipeline
│   └── cli/                       - Command-line tools
├── third_party/
│   ├── tuplan_garage/             - Heuristic planners (PDM-Closed, PDM-Open, etc.)
│   └── interPlan/                 - Interactive closed-loop benchmark scenarios
├── tutorials/                     - nuPlan framework tutorials (upstream)
└── docs/                          - Setup and documentation
```

Our contributions live primarily in `nuplan/planning/` alongside the upstream code.

> **VLA training repo:** To be linked here upon acceptance.

---

## Dependencies and Upstream Projects

| Project | Role | License |
|---|---|---|
| [nuplan-devkit](https://github.com/motional/nuplan-devkit) | Core simulation & evaluation framework | Apache 2.0 |
| [tuplan_garage](https://github.com/autonomousvision/tuplan_garage) | Rule-based planners (PDM family) for trace extraction | Apache 2.0 |
| [interPlan](https://github.com/mh0797/interPlan) | Interactive scenario benchmark | Apache 2.0 |

---

## Installation

**1. Set up the nuPlan dataset**

See the [nuPlan dataset setup guide](https://nuplan-devkit.readthedocs.io/en/latest/dataset_setup.html).

**2. Create and activate the conda environment**

```bash
conda env create -f environment.yml
conda activate nuplan
```

**3. Install this devkit**

```bash
pip install -e .
```

**4. Install third-party extensions**

```bash
pip install -e third_party/tuplan_garage
pip install -e third_party/interPlan
```

**5. Set environment variables**

Add to your `~/.bashrc` or `~/.zshrc`:

```bash
export NUPLAN_DATA_ROOT="$HOME/nuplan/dataset"
export NUPLAN_MAPS_ROOT="$HOME/nuplan/dataset/maps"
export NUPLAN_EXP_ROOT="$HOME/nuplan/exp"
export NUPLAN_DEVKIT_ROOT="$PWD"  # or absolute path to this repo
```

---

## Getting Started

> Detailed usage instructions will be added as the pipeline stabilizes.

Run a simulation with PDM-Closed to extract reasoning traces:

```bash
python nuplan/planning/script/run_simulation.py \
  +simulation=closed_loop_nonreactive_agents \
  planner=pdm_closed_planner \
  scenario_filter=val14_split \
  scenario_builder=nuplan \
  hydra.searchpath="[pkg://tuplan_garage.planning.script.config.common, \
                     pkg://tuplan_garage.planning.script.config.simulation, \
                     pkg://nuplan.planning.script.config.common, \
                     pkg://nuplan.planning.script.experiments]"
```

---

## Citation

This project is currently under review. A citation will be provided upon paper release.

If you use the underlying frameworks, please also cite:

```bibtex
@INPROCEEDINGS{nuplan,
  title     = {NuPlan: A closed-loop ML-based planning benchmark for autonomous vehicles},
  author    = {H. Caesar, J. Kabzan, K. Tan et al.},
  booktitle = {CVPR ADP3 workshop},
  year      = {2021}
}

@InProceedings{Dauner2023CORL,
  title     = {Parting with Misconceptions about Learning-based Vehicle Motion Planning},
  author    = {Dauner, Daniel and Hallgarten, Marcel and Geiger, Andreas and Chitta, Kashyap},
  booktitle = {Conference on Robot Learning (CoRL)},
  year      = {2023}
}

@article{hallgarten2024interplan,
  title   = {Can Vehicle Motion Planning Generalize to Realistic Long-tail Scenarios?},
  author  = {Hallgarten, Marcel and Zapatas, Julian and Stoll, Martin and Renz, Katrin and Geiger, Andreas and Zell, Andreas},
  journal = {arXiv preprint arXiv:2404.07569},
  year    = {2024}
}
```

---

## License

This project is licensed under the **Apache License 2.0**. See [`LICENSE.txt`](LICENSE.txt) and [`NOTICE`](NOTICE) for details.

This repository is adapted from [nuplan-devkit](https://github.com/motional/nuplan-devkit) (Copyright 2021 Motional), [tuplan_garage](https://github.com/autonomousvision/tuplan_garage) (Copyright 2023 Daniel Dauner et al.), and [interPlan](https://github.com/mh0797/interPlan). All are licensed under Apache 2.0. We are not affiliated with Motional.

---

## Acknowledgements

We thank the authors of [nuplan-devkit](https://github.com/motional/nuplan-devkit), [tuplan_garage](https://github.com/autonomousvision/tuplan_garage), and [interPlan](https://github.com/mh0797/interPlan) for open-sourcing their excellent work, which this project builds upon.
