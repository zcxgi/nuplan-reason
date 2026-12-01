# Neuro-Symbolic Drive: Rule-Grounded Faithful Reasoning for Driving VLAs

**Xiangbo Gao**¹<sup>&#42;</sup>, **Xiukun Huang**²<sup>&#42;†</sup>, **Boyu Lu**³, **Junge Zhang**⁴, **Mengjie Mao**⁵, **Jiachen Li**⁴, **Wei Xiong**, **Zhengzhong Tu**¹

¹ Texas A&M University · ² Carnegie Mellon University · ³ University of Maryland<br>
⁴ University of California, Riverside · ⁵ University of Pittsburgh

<sup>&#42;</sup> Equal contribution · <sup>†</sup> Project lead

[![arXiv paper 2606.23938](https://img.shields.io/badge/arXiv-2606.23938-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2606.23938)&nbsp;
[![Model inference code on GitHub](https://img.shields.io/badge/GitHub-Inference%20code-2563A6?logo=github&logoColor=white)](https://github.com/XiangboGaoBarry/Neural-Symbolic-Drive)&nbsp;
[![Model checkpoint on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Checkpoint-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/xiangbog/Neural-Symbolic-Drive)&nbsp;
[![Reasoning dataset on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Dataset-FFD21E?logo=huggingface&logoColor=FFD21E)](https://huggingface.co/datasets/NeuroSymbolicDrive/NeuroSymbolicDrive-Reasoning)&nbsp;
[![Cite this paper with BibTeX](https://img.shields.io/badge/Cite-BibTeX-087E72?logo=latex&logoColor=white)](#citation)

## Overview

Two repositories accompany our [Neuro-Symbolic Drive paper](https://arxiv.org/abs/2606.23938).

- **`nuplan-reason` (this repository)** generates the training examples. At each planning step in nuPlan simulation, it pairs the chosen trajectory with a **rule-grounded reasoning trace** explaining how the planner selected it.
- **[Neural-Symbolic-Drive](https://github.com/XiangboGaoBarry/Neural-Symbolic-Drive)** provides inference and evaluation code for the driving VLA. We fine-tuned **Qwen3.5-4B** on the trace–trajectory pairs generated here so the model can predict both the reasoning and the future trajectory from driving observations.

Pre-generated reasoning demonstrations from all three planners (IDM, IDM-MOBIL, and PDM-Closed; 7,654 JSON files across 3,827 nuPlan scenario exports) are published on Hugging Face at [`NeuroSymbolicDrive/NeuroSymbolicDrive-Reasoning`](https://huggingface.co/datasets/NeuroSymbolicDrive/NeuroSymbolicDrive-Reasoning). The inference code loads the model checkpoint from [`xiangbog/Neural-Symbolic-Drive`](https://huggingface.co/xiangbog/Neural-Symbolic-Drive), and the model, dataset, and paper are grouped in the [Neuro-Symbolic Drive Hugging Face collection](https://huggingface.co/collections/NeuroSymbolicDrive/neuro-symbolic-drive-6b0e226cbb0fc83536810257).

## Method

[![IDM, IDM-MOBIL, and PDM-Closed produce decision traces. A scenario-aware selector chooses a trace to supervise the driving VLA alongside its trajectory.](docs/method.png)](docs/NSDrive.pdf)

[Open the full-resolution method figure (PDF)](docs/NSDrive.pdf)

1. **Run the planners.** IDM models car following, IDM-MOBIL evaluates lane changes, and PDM-Closed scores candidate trajectories.
2. **Extract the decisions.** Record the active constraints, interacting agents, and maneuver choices for each planner. For PDM-Closed, the trace also captures the scores behind the selected proposal.
3. **Build training examples.** Select a planner trace for the scenario and pair its reasoning and trajectory with multi-view camera observations.

## Repository Structure

This repository is adapted from [nuplan-devkit](https://github.com/motional/nuplan-devkit) and integrates two third-party extensions as Git submodules.

```
nuplan-reason/                     - Reasoning trace extraction (this repo)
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

---

## Dependencies and Upstream Projects

| Project | Role | License |
|---|---|---|
| [nuplan-devkit](https://github.com/motional/nuplan-devkit) | Core simulation & evaluation framework | Apache 2.0 |
| [tuplan_garage](https://github.com/autonomousvision/tuplan_garage) | Rule-based planners (PDM family) for trace extraction | Apache 2.0 |
| [interPlan](https://github.com/mh0797/interPlan) | Interactive scenario benchmark | Apache 2.0 |

---

## Installation

From the repository root, fetch the planner revisions used for trace extraction.

```bash
git submodule update --init --recursive
```

**1. Set up the nuPlan dataset**

Download the logs, maps, and matching camera data using the [nuPlan dataset setup guide](docs/dataset_setup.md).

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

From the repository root, set the dataset, map, and output paths for your installation.

```bash
export NUPLAN_DATA_ROOT="$HOME/nuplan/dataset"
export NUPLAN_MAPS_ROOT="$HOME/nuplan/dataset/maps"
export NUPLAN_EXP_ROOT="$HOME/nuplan/exp"
export NUPLAN_DEVKIT_ROOT="$PWD"  # or absolute path to this repo
```

---

## Getting Started

To collect detailed PDM-Closed traces for one scenario, set `DB_FILE` to a nuPlan log with matching camera files under `$NUPLAN_DATA_ROOT/nuplan-v1.1/sensor_blobs`. Use log playback for camera-based training examples. PDM-Closed still proposes a trajectory at each step, while the next step starts at the recorded ego pose that matches the camera images.

```bash
DB_FILE=/path/to/log.db
python -m nuplan.planning.script.run_simulation \
  +simulation=open_loop_boxes \
  planner=reasoning_pdm_closed_planner \
  scenario_builder=nuplan \
  "scenario_builder.db_files=[$DB_FILE]" \
  scenario_builder.include_cameras=true \
  scenario_filter=all_scenarios \
  scenario_filter.limit_total_scenarios=1 \
  'callback=[reasoning_demonstration_callback_detailed]' \
  worker=sequential
```

The callback writes three-camera and eight-camera JSON examples under `reasoning_demonstrations/` in the simulation output directory. If you prefer to use the pre-generated traces directly instead of running simulation, download them from [`NeuroSymbolicDrive/NeuroSymbolicDrive-Reasoning`](https://huggingface.co/datasets/NeuroSymbolicDrive/NeuroSymbolicDrive-Reasoning) and resolve the relative camera paths against your local nuPlan `sensor_blobs` directory as described in the dataset card.

---

## Citation

If you use Neuro-Symbolic Drive in your work, please cite our paper.

```bibtex
@article{gao2026neuro,
  title={Neuro-Symbolic Drive: Rule-Grounded Faithful Reasoning for Driving VLAs},
  author={Gao, Xiangbo and Huang, Xiukun and Lu, Boyu and Zhang, Junge and Mao, Mengjie and Li, Jiachen and Xiong, Wei and Tu, Zhengzhong},
  journal={arXiv preprint arXiv:2606.23938},
  year={2026}
}
```

If you use the underlying frameworks, please also cite their papers.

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
  author  = {Hallgarten, Marcel and Zapata, Julian and Stoll, Martin and Renz, Katrin and Zell, Andreas},
  journal = {arXiv preprint arXiv:2404.07569},
  year    = {2024}
}
```

---

## License

Neuro-Symbolic Drive code and our modifications to the nuPlan devkit are licensed under the [Apache License 2.0](LICENSE.txt). The planner forks retain their own licenses. See the [pinned submodule licenses](third_party/README.md) and [third-party notices](NOTICE).

The nuPlan dataset is distributed separately under its [terms of use](https://www.nuscenes.org/terms-of-use).

---

## Acknowledgements

We thank the authors of [nuplan-devkit](https://github.com/motional/nuplan-devkit), [tuplan_garage](https://github.com/autonomousvision/tuplan_garage), and [interPlan](https://github.com/mh0797/interPlan) for open-sourcing their excellent work, which this project builds upon.
