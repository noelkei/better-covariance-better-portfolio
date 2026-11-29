# Build the report from the frozen run artifacts.
#   make          regenerate tables/macros and build main.pdf
#   make clean    remove LaTeX intermediates (keeps main.pdf and generated/)
PYTHON ?= python3

all: main.pdf

generated/macros.tex: scripts/make_generated.py ../runs/study_t/2026-11-14-scientific/results.json ../runs/study_a/2026-11-14-scientific/summary.json
	$(PYTHON) -I scripts/make_generated.py > /dev/null

main.pdf: generated/macros.tex main.tex $(wildcard sections/*.tex) ../../references/references.bib
	latexmk -pdf main.tex

clean:
	latexmk -c

.PHONY: all clean
