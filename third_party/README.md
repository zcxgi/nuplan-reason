# Third-party planners

This project uses Git submodules to pin the planner forks used for trace extraction. Run `git submodule update --init --recursive` from the repository root to check out both revisions.

| Submodule | Upstream project | License at the pinned revision |
| --- | --- | --- |
| `tuplan_garage` provides PDM-Closed trajectory proposals and scoring | [tuPlan Garage](https://github.com/autonomousvision/tuplan_garage) | [Apache 2.0](https://github.com/zcxgi/tuplan_garage/blob/b51d5d04fac1bd4389653b9ab2ff73ea88f435a3/LICENSE) |
| `interPlan` provides the IDM-MOBIL planner and interactive scenarios | [interPlan](https://github.com/mh0797/interPlan) | [Apache 2.0](https://github.com/zcxgi/interPlan/blob/34c73d48a9750cda6f4466055c00bf11b9e20d27/LICENSE) |

Each submodule retains its own license and any file-specific notices.
