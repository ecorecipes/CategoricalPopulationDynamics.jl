.PHONY: build cache audit shadows mdgen html pdf clean all

LIB := CpmProofs

PANDOC_FLAGS = --standalone --toc --mathjax \
    --css=style.css \
    --metadata title="Formal Verification of CategoricalProjectionModels.jl" \
    --metadata author="Simon Frost" \
    --highlight-style=tango

# Order matches CpmProofs.lean imports (dependency order)
MD_FILES = \
    StochCat.md Integration.md CondKernel.md KanBridge.md \
    Adjunction.md Dispersal.md KernelAlgebra.md \
    BinExample.md CompositeError.md MultiBin.md MarkovCat.md \
    TrapezoidalRule.md NonUniformPartition.md ProductBin.md BoxBin.md \
    SimpsonRule.md \
    MeasDet.md StochConvergence.md SpectralConvergence.md \
    EnvStochastic.md RandCategory.md \
    MonoidalStoch.md StochMarkov.md \
    StochSelfEnrichment.md WeightedColimit.md EnrichedKanExtension.md \
    EnrichedBridge.md Enriched.md

all: build mdgen html

# Fetch prebuilt Mathlib oleans (run once per Mathlib revision)
cache:
	lake exe cache get

# Build the Lean 4 project (verifies all proofs with --wfail)
build:
	lake build --wfail

# Fail-closed axiom audit for all headline theorems
audit:
	@mkdir -p .lake
	@lake env lean Audit.lean > .lake/audit.log 2>&1 || { cat .lake/audit.log; exit 1; }
	@cat .lake/audit.log
	python3 scripts/audit.py .lake/audit.log

# ShadowBench SA-PASS semantic-alignment shadows (arXiv:2608.29270v1)
shadows:
	lake build Shadows --wfail
	python3 scripts/check_shadows.py

# Generate markdown from Lean source via mdgen
mdgen:
	rm -rf .mdgen_tmp
	mkdir -p .mdgen_tmp
	lake exe mdgen CpmProofs .mdgen_tmp
	cat $(addprefix .mdgen_tmp/, $(MD_FILES)) > CpmProofs.md
	rm -rf .mdgen_tmp
	@echo "Generated CpmProofs.md"

# Generate HTML from markdown
html: CpmProofs.md
	pandoc CpmProofs.md -o CpmProofs.html $(PANDOC_FLAGS)
	@echo "Generated CpmProofs.html"

# Generate PDF from markdown
pdf: CpmProofs.md
	pandoc CpmProofs.md -o CpmProofs.pdf \
	    --pdf-engine=lualatex \
	    --toc \
	    --metadata title="Formal Verification of CategoricalProjectionModels.jl" \
	    --metadata author="Simon Frost" \
	    --highlight-style=tango \
	    -H header.tex
	@echo "Generated CpmProofs.pdf"

clean:
	rm -f CpmProofs.html CpmProofs.pdf CpmProofs.md
	rm -rf .mdgen_tmp
