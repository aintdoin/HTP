# HyperTree Planning: Enhancing LLM Reasoning via Hierarchical Thinking

<p align="center">
  <strong>ICML 2025</strong>
</p>

<p align="center">
  <a href="https://aintdoin.github.io/hypertree-planning.github.io/">Project Page</a> ·
  <a href="https://proceedings.mlr.press/v267/gui25b.html">Official Paper</a> ·
  <a href="https://arxiv.org/abs/2505.02322">arXiv</a>
</p>

<p align="center">
  <em>Plan with a hypertree, not a chain.</em>
</p>

HyperTree Planning (HTP) is a reasoning framework for complex planning with large language models. It organizes a planning problem as a hypertree, allowing the model to decompose long reasoning chains, isolate diverse constraints, solve multiple sub-tasks, and assemble the results into a coherent plan.

With Gemini-1.5-Pro, HTP achieves a **3.6× improvement over o1-preview on TravelPlanner** and delivers consistent gains across TravelPlanner, PlanBench, and Natural Plan.

<p align="center">
  <img src="./figures/Figure2.png" width="100%" alt="The HyperTree Planning framework: HyperTree Construction, Self-Guided Planning, and Plan Generation">
</p>

## How HTP works

HTP turns complex planning into three coordinated stages:

1. **HyperTree Construction** builds a hierarchical outline from task rules and constraints.
2. **Self-Guided Planning** iteratively expands and refines the outline.
3. **Plan Generation** resolves the sub-tasks and synthesizes a complete final plan.

Unlike a conventional tree, a hyperedge can connect multiple child nodes. This makes the representation well suited to divide-and-conquer reasoning over interdependent planning sub-tasks.

## Benchmarks

| Benchmark | Setting | Entry point |
| --- | --- | --- |
| TravelPlanner | Sole-planning mode | `travelplanner/scripts/run-soleplan.sh` |
| Natural Plan | Trip Planning | `natural_plan/scripts/response.sh` |
| PlanBench | Blocksworld and Mystery Blocksworld | See `PlanBench/README.md` |

## Repository layout

```text
.
├── travelplanner/     # HTP generation and evaluation on TravelPlanner
├── natural_plan/      # Trip Planning experiments
├── PlanBench/         # Blocksworld benchmark and upstream utilities
└── figures/           # README assets
```

## Quick start

### Environment

The released experiments use Python 3.9.

```bash
git clone https://github.com/aintdoin/hypertreeplanning.git
cd hypertreeplanning

conda create -n htp python=3.9 -y
conda activate htp
pip install -r travelplanner/requirements.txt
```

The TravelPlanner database is expected under `travelplanner/database/`. If it is not included in your checkout, download the [TravelPlanner database](https://drive.google.com/file/d/1pF1Sw6pBmq2sFkJvm-LzJOqrmfWoQgxE/view?usp=drive_link) and extract it there.

### TravelPlanner

Run HTP on the validation split:

```bash
bash travelplanner/scripts/run-soleplan.sh
```

For a short smoke test:

```bash
LIMIT=10 bash travelplanner/scripts/run-soleplan.sh
```

Outputs are written to `travelplanner/outputs/`. Evaluate a generated file with:

```bash
bash travelplanner/scripts/eval.sh
```

The launcher can be configured through environment variables:

| Variable | Default | Description |
| --- | --- | --- |
| `SET_TYPE` | `validation` | Dataset split: `train`, `validation`, or `test` |
| `STRATEGY` | `hypertree` | Planning strategy |
| `MODEL_NAME` | `offline-htp` | Planner/model identifier |
| `OUTPUT_DIR` | `travelplanner/outputs` | Output directory or JSONL path |
| `START` | `1` | First example index |
| `LIMIT` | `0` | Number of examples; `0` runs the full split |

### Natural Plan

Natural Plan generation uses an OpenAI-compatible model endpoint:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"
ENGINE=gpt-4o bash natural_plan/scripts/response.sh
```

The default task is Trip Planning. Set `TASK`, `METHOD`, and `ENGINE` to select another configuration. Evaluation can be launched with:

```bash
bash natural_plan/scripts/evaluate.sh
```

### PlanBench

The `PlanBench/` directory retains the upstream benchmark structure and evaluation utilities. See [PlanBench/README.md](./PlanBench/README.md) for dataset details and benchmark-specific usage.

## News

- **2025-07:** HyperTree Planning was published in the Proceedings of ICML 2025.
- **2025-06:** The project website was released.
- **2025-05:** The paper was accepted at ICML 2025.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{pmlr-v267-gui25b,
  title     = {HyperTree Planning: Enhancing LLM Reasoning via Hierarchical Thinking},
  author    = {Gui, Runquan and Wang, Zhihai and Wang, Jie and Ma, Chi and Zhen, Huiling and Yuan, Mingxuan and Hao, Jianye and Lian, Defu and Chen, Enhong and Wu, Feng},
  booktitle = {Proceedings of the 42nd International Conference on Machine Learning},
  pages     = {20694--20722},
  year      = {2025},
  volume    = {267},
  series    = {Proceedings of Machine Learning Research},
  publisher = {PMLR},
  url       = {https://proceedings.mlr.press/v267/gui25b.html}
}
```

## Acknowledgements

The experiments build on [TravelPlanner](https://github.com/OSU-NLP-Group/TravelPlanner), [Natural Plan](https://github.com/google-deepmind/natural-plan), and [PlanBench](https://github.com/harshakokel/PlanBench). We thank the authors of these projects for releasing their code and benchmarks.

## License

The HyperTree Planning code is released under the [MIT License](./LICENSE). Third-party benchmark components remain subject to their original licenses.

## Contact

For questions about the paper or code, contact [Runquan Gui](mailto:rqgui@mail.ustc.edu.cn).
