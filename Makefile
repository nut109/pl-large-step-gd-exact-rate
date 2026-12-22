SHELL := /usr/bin/env bash

.PHONY: sha256 lock-hashes verify-exact verify-cross verify-gaps verify-all independent-checks lean-audit pdf verify-full

PYTHON ?= $(shell [ -x .venv/bin/python ] && echo $(CURDIR)/.venv/bin/python || command -v python3)
SHA256 := $(shell command -v sha256sum >/dev/null 2>&1 && echo sha256sum || echo shasum -a 256)

# Run code/<name>.py, copy its output to logs/<name>.log, and fail if the script fails. Without pipefail
# the exit status would be that of tee. It is set in the recipe and not through .SHELLFLAGS, which GNU Make
# before 3.82 ignores (macOS ships 3.81).
define verifier
@mkdir -p logs
@set -o pipefail; $(PYTHON) code/$(1).py 2>&1 | tee logs/$(1).log
endef

# Check the tree against the committed manifest. Needs no git, so it also works in a downloaded archive.
sha256:
	@test -s SHA256SUMS || { echo "SHA256SUMS is missing or empty; run make lock-hashes"; exit 1; }
	@$(SHA256) -c SHA256SUMS

# Rewrite the manifest: every file tracked by git except the manifest itself ("git add" new files first).
lock-hashes:
	@set -o pipefail; git ls-files -z -- ':!SHA256SUMS' | xargs -0 $(SHA256) > SHA256SUMS.tmp \
		&& mv SHA256SUMS.tmp SHA256SUMS || { rm -f SHA256SUMS.tmp; exit 1; }

verify-exact:
	$(call verifier,certify_exact)
	$(call verifier,certify_exact_ext)

verify-cross:
	$(call verifier,verify_cross_check)
	$(call verifier,verify_cross_check_ext)

# Add-on verifiers closing gaps found by the external review: symbolic derivation of the curve
# identities from the definition (needs sympy), interval cover of the C^3 ramp witness on all of R^2,
# extra-q branch and bound and the "minimum over gamma" certificates in both arithmetics, the
# function-level verification of the polygon witnesses (all pure stdlib), and the item-by-item check of
# the appendices (needs sympy).
verify-gaps:
	$(call verifier,derive_identities)
	$(call verifier,certify_ramp_cover)
	$(call verifier,certify_gamma_opt)
	$(call verifier,certify_polygon_function)
	$(call verifier,verify_cross_check_gamma)
	$(call verifier,certify_appendix_inequalities)

verify-all: verify-exact verify-cross verify-gaps

# Double-precision re-implementation written from the manuscript alone (needs numpy, scipy).
# Numerical evidence only; see independent_checks/README.md.
independent-checks:
	@cd independent_checks && for s in check_main check_premises check_gamma_bounds check_branchB check_71 check_reach check_more; do \
		echo "== $$s"; $(PYTHON) $$s.py || exit 1; done

# Build the Lean development and fail if any of it depends on a non-standard axiom (needs Lean and Mathlib).
lean-audit:
	@set -o pipefail; cd lean && lake build && lake env lean scripts/PrintAxioms.lean 2>&1 | tee AUDIT.axioms.log

pdf:
	@mkdir -p logs
	@command -v pdflatex >/dev/null 2>&1 || { echo "pdflatex not found"; exit 1; }
	@cd paper && (pdflatex -interaction=nonstopmode -halt-on-error main.tex > ../logs/pdflatex.log 2>&1 && pdflatex -interaction=nonstopmode -halt-on-error main.tex >> ../logs/pdflatex.log 2>&1 || (tail -n 40 ../logs/pdflatex.log >&2; exit 1))

# The manifest is checked first, because the verifiers then overwrite logs/ and the new logs contain other run
# times. It is not regenerated here: a check against a manifest written a moment earlier cannot fail.
verify-full:
	@$(MAKE) sha256
	@$(MAKE) verify-all lean-audit pdf
