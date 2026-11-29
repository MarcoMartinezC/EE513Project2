# One-command reproduction:   make reproduce
# Same chain on the simulated camera (no captures needed):   make demo
#
# Override any variable on the command line, e.g.  make train ISOS="100 3200" STEPS=5000

# the course environment
PY        ?= ../.venv/bin/python
CONFIG    ?= config/camera.yaml
DATA      ?= data
ISOS      ?= 100 800 3200          # ISOs of your bursts (folders data/burst/iso<ISO>)
EVAL_ISO  ?= 3200                  # the burst used for the classical-vs-learned table
# 3,000 steps undertrained the models (decisions log)
STEPS     ?= 30000
CROP      ?= 0                     # e.g. CROP=2048 for fast development runs
# the detail scene used in the report; DSC_ names carry no ISO, so give it
DETAIL    ?= $(DATA)/detail/DSC_2223.NEF
DETAIL_ISO ?= 100
POOL_RAWS ?= $(wildcard $(DATA)/pool/*.NEF) $(DETAIL)
RUN       ?= runs/dncnn_all_30k
# single-ISO model for the noise-mismatch study
RUN_HIGH  ?= runs/dncnn_3200_30k
HIGH_ISO  ?= $(lastword $(ISOS))
PROJECT1_URL ?= https://github.com/MarcoMartinezC/EE513Project1
LATENCY   ?= latency_$(basename $(notdir $(DETAIL)))_learned.json
DERIVED   ?= $(DATA)/derived

.PHONY: help setup test calibrate references demosaic ablation pool train evaluate export benchmark detect results reproduce demo clean-demo

help:
	@grep -E '^#' Makefile | head -6; echo; echo "targets: setup test calibrate references demosaic ablation pool train evaluate export benchmark detect results reproduce demo"

setup:
	uv sync --group learning --group dev

test:
	$(PY) -m pytest

calibrate:
	$(PY) scripts/calibrate.py --config $(CONFIG)

references:
	@for iso in $(ISOS); do $(PY) scripts/build_reference.py --config $(CONFIG) --burst $(DATA)/burst/iso$$iso --crop $(CROP) || exit 1; done

demosaic:
	$(PY) scripts/score_demosaic.py --config $(CONFIG) --reference $(DERIVED)/burst_iso$(firstword $(ISOS)).npz
	@if [ -n "$(DETAIL)" ]; then $(PY) scripts/score_demosaic.py --config $(CONFIG) --raw $(DETAIL); fi

ablation:
	@for iso in $(ISOS); do $(PY) scripts/ablation.py --config $(CONFIG) --reference $(DERIVED)/burst_iso$$iso.npz || exit 1; done

pool:
	$(PY) scripts/build_clean_pool.py --config $(CONFIG) $(POOL_RAWS) --exclude-burst $(DATA)/burst

train:
	$(PY) scripts/train_denoiser.py --config $(CONFIG) --isos $(ISOS) --steps $(STEPS) --out $(RUN)
	$(PY) scripts/train_denoiser.py --config $(CONFIG) --isos $(HIGH_ISO) --steps $(STEPS) --out $(RUN_HIGH)

evaluate:
	@for iso in $(ISOS); do $(PY) scripts/eval_denoisers.py --config $(CONFIG) --reference $(DERIVED)/burst_iso$$iso.npz --model all=$(RUN)/model.pt --model iso$(HIGH_ISO)=$(RUN_HIGH)/model.pt || exit 1; done

export:
	$(PY) scripts/export_onnx.py $(RUN)/model.pt --sizes 512 1024 2048 --full 1864 2800 --gpu

benchmark:
	$(PY) scripts/benchmark_pipeline.py --config $(CONFIG) $(DETAIL) --iso $(DETAIL_ISO) --runs 5
	$(PY) scripts/benchmark_pipeline.py --config $(CONFIG) $(DETAIL) --iso $(DETAIL_ISO) --runs 5 --denoise learned --model $(RUN)/model.pt

detect:
	$(PY) scripts/detect_compare.py --config $(CONFIG) --scenes $(DATA)/detector --wb as-shot

results:
	$(PY) scripts/make_results_json.py --config $(CONFIG) --run $(RUN) --project1-url $(PROJECT1_URL) --latency-file $(LATENCY)

reproduce: test calibrate references demosaic ablation pool train evaluate export benchmark detect results

# ---------------------------------------------------------------------------
# The same chain on the simulated camera (detector step skipped: no objects).
demo:
	$(PY) scripts/make_synthetic_data.py --out $(DATA)/synthetic
	$(MAKE) calibrate references demosaic ablation pool train evaluate export benchmark \
		CONFIG=$(DATA)/synthetic/camera.yaml DATA=$(DATA)/synthetic DERIVED=$(DATA)/synthetic/derived \
		ISOS="100 1600 6400" STEPS=1500 RUN=$(DATA)/synthetic/runs/all RUN_HIGH=$(DATA)/synthetic/runs/high \
		DETAIL=$(DATA)/synthetic/detail/detail.npz DETAIL_ISO=1600 \
		POOL_RAWS="$(DATA)/synthetic/detail/detail.npz" PY="$(PY)"

clean-demo:
	rm -rf $(DATA)/synthetic
