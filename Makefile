PYTHON ?= python3

.PHONY: help test verify-results lint figures plot-revin plot-ablations verify

help:
	@echo "Targets:"
	@echo "  make test            - Run unit tests (models, decomposition, RevIN, metrics, results integrity)"
	@echo "  make verify-results  - Audit committed CSV/JSON results and README links (no torch required)"
	@echo "  make lint            - Syntax-check all Python modules and tests"
	@echo "  make figures         - Render all seven figures from saved results (no training)"
	@echo "  make plot-revin      - Regenerate figures/fig5_revin_comparison.png from results/revin_compare.csv"
	@echo "  make plot-ablations  - Regenerate figures/fig6_weights_and_individual.png from ablation results"
	@echo "  make verify          - Run test + lint"

test:
	$(PYTHON) -m unittest discover -s tests -v

verify-results:
	$(PYTHON) -m unittest discover -s tests -p test_results_integrity.py -v

lint:
	$(PYTHON) -m py_compile src/*.py src/*/*.py scripts/*.py tests/*.py

plot-revin:
	$(PYTHON) src/viz/plot_revin.py

plot-ablations:
	$(PYTHON) src/viz/plot_ablations.py

figures: plot-revin plot-ablations
	$(PYTHON) src/report/framework_diagram.py
	$(PYTHON) src/viz/make_figures.py

verify: test lint
