# Reproduction entry points. Run from the repository root.
#   make test         unit and fixture tests (no data needed, about 1 minute)
#   make figures      rebuild the Study T/A figures and tables from the committed run artifacts
#   make report       rebuild the LaTeX report (needs a TeX installation)
#   make french-data  download the frozen public French archives and check their hashes: the daily file
#                     (B1, A5, Study H) and the monthly file (Study H firm counts only)
#   make all          test + figures + report
# Scientific reruns create new run directories and never overwrite; see README "Reproduce".
PYTHON ?= .venv/bin/python
FRENCH_URL = https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/49_Industry_Portfolios_daily_CSV.zip
FRENCH_SHA = 18c29af8ef5b7eb41a8d8e6c7653ac9319c9d3e7c27d88c252432fd1e08e2342
FRENCH_DIR = data/sources/french/2026-11-13
# Monthly archive: only its "Number of Firms in Portfolios" section is read (Study H panel rule, A7).
FRENCH_MONTHLY_URL = https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp_202412/49_Industry_Portfolios_CSV.zip
FRENCH_MONTHLY_SHA = 1226aa3764ac454bac9509e57a8cbe99882ef3009aa2d3d99f613d4fdcb1f796
FRENCH_MONTHLY_DIR = data/sources/french/2026-11-14

all: test figures report

test:
	$(PYTHON) -m pytest -q

# Rebuilt into build/ from copies of the committed artifacts, so tracked files are never rewritten.
figures:
	rm -rf build/figures && mkdir -p build/figures
	cp -R reports/runs/study_t/2026-11-14-scientific build/figures/study_t
	cp -R reports/runs/study_a/2026-11-14-scientific build/figures/study_a
	cp -R reports/runs/study_a_supplement/2026-11-14-supplement build/figures/study_a_supplement
	$(PYTHON) scripts/figure_study_t.py build/figures/study_t
	$(PYTHON) scripts/report_study_a.py build/figures/study_a
	$(PYTHON) scripts/report_study_a_supplement.py build/figures/study_a_supplement
	@echo "figures and tables rebuilt under build/figures"

report:
	$(MAKE) -C reports/paper PYTHON=../../$(PYTHON)

french-data:
	@if [ -f $(FRENCH_DIR)/49_Industry_Portfolios_daily_CSV.zip ]; then echo "already present"; else \
	  mkdir -p $(FRENCH_DIR) && curl -q --fail --silent --show-error --proto =https --max-time 120 \
	    -o $(FRENCH_DIR)/49_Industry_Portfolios_daily_CSV.zip $(FRENCH_URL); fi
	@echo "$(FRENCH_SHA)  $(FRENCH_DIR)/49_Industry_Portfolios_daily_CSV.zip" | shasum -a 256 -c -
	@if [ -f $(FRENCH_MONTHLY_DIR)/49_Industry_Portfolios_CSV.zip ]; then echo "already present"; else \
	  mkdir -p $(FRENCH_MONTHLY_DIR) && curl -q --fail --silent --show-error --proto =https --max-time 120 \
	    -o $(FRENCH_MONTHLY_DIR)/49_Industry_Portfolios_CSV.zip $(FRENCH_MONTHLY_URL); fi
	@echo "$(FRENCH_MONTHLY_SHA)  $(FRENCH_MONTHLY_DIR)/49_Industry_Portfolios_CSV.zip" | shasum -a 256 -c -

.PHONY: all test figures report french-data
