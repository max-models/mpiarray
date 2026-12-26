# Development environment (uv), README (Quarto) and the documentation site (docs/, Astro + Starlight).
# Notebook tool: starlight-notebooks, from @max-models/maxpages (docs/node_modules).
PYTHON ?= .venv/bin/python
NOTEBOOKS = cd docs && $(DOCS_ENV) npx starlight-notebooks
TUTORIALS = --source ../tutorials --mpi-ranks 1  # on one rank, with the stand-in for MPI
DOCS_ENV = DOCS_PYTHON=$(shell $(PYTHON) -c "import sys; print(sys.executable)")
FORCE ?=
# Open MPI needs --oversubscribe for more ranks than cores; with MPICH: make coverage MPIEXEC=mpiexec
MPIEXEC ?= mpiexec --oversubscribe

.PHONY: help install test coverage lint readme readme-check docs-install docs-notebooks docs-hero docs-dev docs-build docs-preview docs-clean

help:  ## list the targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install:  ## uv sync with the dev extra, and the pre-commit hooks
	uv sync --extra dev
	uv run pre-commit install

test:  ## pytest with coverage (serial, so without the 95% of `make coverage`)
	uv run pytest --cov --cov-fail-under=0 .

coverage:  ## coverage of the serial and the MPI runs combined, which must be at least 95% (needs mpiexec)
	rm -f .coverage .coverage.*
	.venv/bin/python -m coverage run -m pytest -q -p no:cacheprovider
	for n in 2 3 4 6; do \
		$(MPIEXEC) -n $$n .venv/bin/python -m coverage run -m pytest -q -p no:cacheprovider || exit 1; \
	done
	.venv/bin/python -m coverage combine -q
	.venv/bin/python -m coverage report

lint:  ## the pre-commit hooks on every file, pyright and ty, as in CI
	uvx pre-commit run --all-files
	uv run pyright src/
	uv run ty check

readme:  ## render README.md from README.qmd with quarto
	quarto render README.qmd --to gfm

readme-check:  ## fail if README.md is out of date with README.qmd
	$(MAKE) readme
	git diff --exit-code README.md

docs-install:  ## Python docs extra and the npm packages
	uv sync --extra docs
	cd docs && npm ci

docs-notebooks:  ## execute the changed guides and tutorials and convert all of them (FORCE=1 reruns all)
	$(NOTEBOOKS) execute $(if $(FORCE),--force,)
	$(NOTEBOOKS) convert
	$(NOTEBOOKS) execute $(TUTORIALS) $(if $(FORCE),--force,)
	$(NOTEBOOKS) convert $(TUTORIALS)

docs-hero:  ## redraw the home page figure (docs/src/assets/hero.svg)
	$(MPIEXEC) -n 4 $(PYTHON) docs/hero.py

docs-dev:  ## live preview at http://localhost:4321/mpiarray/
	$(NOTEBOOKS) convert
	$(NOTEBOOKS) convert $(TUTORIALS)
	cd docs && $(DOCS_ENV) DOCS_VALIDATE_LINKS=false npm run dev

docs-build:  ## execute notebooks and build the static site in docs/dist, as in CI
	cd docs && npm run check:mdx && $(DOCS_ENV) npm run build

docs-preview:  ## serve docs/dist
	cd docs && npm run preview

docs-clean:  ## remove generated pages, assets and build output
	$(NOTEBOOKS) clean
	$(NOTEBOOKS) clean $(TUTORIALS)
	rm -rf docs/dist docs/.astro
