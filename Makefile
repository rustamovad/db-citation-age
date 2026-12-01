# make reproduce  : check the headline numbers of the paper from the released tables (< 1 minute, no network)
# make figures    : redraw Figures 2-8 of the paper that are built from the released tables to figures/
# make tables     : write the paper's tables (yearly, RQ3, variance, destinations) to tables/
PY ?= python3   # use PY=/path/to/venv/bin/python if pandas/statsmodels are in a virtualenv
reproduce:
	$(PY) code/reproduce_from_release.py data
figures:
	$(PY) code/make_paper_figures.py data figures
	mkdir -p figures && $(PY) code/make_destination_tree.py data figures
	$(PY) code/make_memory_figure.py data figures
	$(PY) code/make_more_figures.py data figures
tables:
	$(PY) code/make_paper_tables.py data tables
install:
	$(PY) -m pip install pandas numpy statsmodels matplotlib scipy
.PHONY: reproduce tables figures install
