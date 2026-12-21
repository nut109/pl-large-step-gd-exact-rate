SHELL := /usr/bin/env bash
.SHELLFLAGS := -o pipefail -c

.PHONY: sha256 lock-hashes verify-exact verify-cross verify-gaps verify-all independent-checks lean-audit pdf verify-full

PYTHON ?= $(shell [ -x .venv/bin/python ] && echo .venv/bin/python || command -v python3)

sha256:
	@if [ -f SHA256SUMS ] && [ -s SHA256SUMS ]; then \
		(command -v sha256sum >/dev/null && sha256sum -c SHA256SUMS) || shasum -a 256 -c SHA256SUMS; \
	else \
		echo "No non-empty SHA256SUMS yet; run make lock-hashes"; \
		exit 1; \
	fi

lock-hashes:
	@mkdir -p logs
	@(command -v sha256sum >/dev/null && H="sha256sum" || H="shasum -a 256"; \
		: > SHA256SUMS; \
		find code scripts logs 00_spec 01_ledger 02_prior_art independent_checks lean -type f \
			! -path '*/.lake/*' ! -path '*/build/*' ! -path '*/__pycache__/*' \
			! -name '*.olean' ! -name '*.ilean' ! -name '*.trace' ! -name '*.hash' \
			! -name '*.pyc' ! -name '*.pyo' ! -name '*.tmp' ! -name '*.o' ! -name '*.so' \
			! -name '.DS_Store' ! -name 'WORKFLOW_STATE.json' 2>/dev/null | LC_ALL=C sort | \
			while IFS= read -r f; do $$H "$$f" >> SHA256SUMS; done)

verify-exact:
	@mkdir -p logs
	@if [ -f code/certify_exact.py ]; then $(PYTHON) code/certify_exact.py 2>&1 | tee logs/certify_exact.log; fi
	@if [ -f code/certify_exact_ext.py ]; then $(PYTHON) code/certify_exact_ext.py 2>&1 | tee logs/certify_exact_ext.log; fi

verify-cross:
	@mkdir -p logs
	@if [ -f code/verify_cross_check.py ]; then $(PYTHON) code/verify_cross_check.py 2>&1 | tee logs/verify_cross_check.log; fi
	@if [ -f code/verify_cross_check_ext.py ]; then $(PYTHON) code/verify_cross_check_ext.py 2>&1 | tee logs/verify_cross_check_ext.log; fi

# Add-on verifiers closing gaps found by the external review: symbolic derivation of the curve
# identities from the definition (needs sympy), interval cover of the C^3 ramp witness on all of R^2,
# extra-q branch and bound and the "minimum over gamma" certificates in both arithmetics, and the
# function-level verification of the polygon witnesses (all pure stdlib).
verify-gaps:
	@mkdir -p logs
	@$(PYTHON) code/derive_identities.py 2>&1 | tee logs/derive_identities.log
	@$(PYTHON) code/certify_ramp_cover.py 2>&1 | tee logs/certify_ramp_cover.log
	@$(PYTHON) code/certify_gamma_opt.py 2>&1 | tee logs/certify_gamma_opt.log
	@$(PYTHON) code/certify_polygon_function.py 2>&1 | tee logs/certify_polygon_function.log
	@$(PYTHON) code/verify_cross_check_gamma.py 2>&1 | tee logs/verify_cross_check_gamma.log
	@$(PYTHON) code/certify_appendix_inequalities.py 2>&1 | tee logs/certify_appendix_inequalities.log

verify-all: verify-exact verify-cross verify-gaps

# Double-precision re-implementation written from the manuscript alone (needs numpy, scipy).
# Numerical evidence only; see independent_checks/README.md.
independent-checks:
	@cd independent_checks && for s in check_main check_premises check_gamma_bounds check_branchB check_71 check_reach check_more; do \
		echo "== $$s"; $(PYTHON) $$s.py || exit 1; done

lean-audit:
	@if [ -f lean/lakefile.toml ] || [ -f lean/lakefile.lean ]; then \
		cd lean && lake build && ([ ! -f scripts/PrintAxioms.lean ] || lake env lean scripts/PrintAxioms.lean 2>&1 | tee AUDIT.axioms.log); \
	fi

pdf:
	@mkdir -p logs
	@if [ -f paper/main.tex ] && command -v pdflatex >/dev/null 2>&1; then \
		cd paper && (pdflatex -interaction=nonstopmode -halt-on-error main.tex > ../logs/pdflatex.log 2>&1 && pdflatex -interaction=nonstopmode -halt-on-error main.tex >> ../logs/pdflatex.log 2>&1 || (tail -n 40 ../logs/pdflatex.log >&2; exit 1)); \
	fi

verify-full: verify-all lean-audit pdf lock-hashes sha256
