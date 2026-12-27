PY   := ./venv/bin/python
ENGINE_PORT ?= 8600

.PHONY: help engine test lint security

help:
	@echo "make engine     the engine over http       [ENGINE_PORT=8600]"
	@echo "make test       the boundary contract and the requirements checks"
	@echo "make lint       undefined names"
	@echo "make security   the scans ci runs: sast, deps, secrets"

engine:
	@PORT=$(ENGINE_PORT) $(PY) -m promythium_engine.server

test:
	@$(PY) tests/test_engine.py
	@$(PY) tests/test_requirements.py

# Same pins as ci.yml. gitleaks reads history and the index: the tree may hold a live `.env`.
PYFLAKES_VERSION  ?= 3.4.0
SEMGREP_VERSION   ?= 1.174.0
PIP_AUDIT_VERSION ?= 2.10.1
GITLEAKS_VERSION  ?= 8.30.1
GITLEAKS_SHA256   ?= 551f6fc83ea457d62a0d98237cbad105af8d557003051f41f3e7ca7b3f2470eb
TOOLS := .tools

# Ignored, neither can be reached from here: CVE-2026-137940 is in Pillow's
# ImageMath, CVE-2026-145808 in the server of `transformers serve`.
AUDIT_IGNORE := --ignore-vuln CVE-2026-137940 --ignore-vuln CVE-2026-145808
LAYERS := core imaging transcribe audio-ml vision

# The tool is asserted present first, or a missing module would grep as clean.
lint: $(TOOLS)/bin/pyflakes
	@$(TOOLS)/bin/python -c "import pyflakes" \
	  || { echo "pyflakes did not install" >&2; exit 1; }
	@bad=$$($(TOOLS)/bin/python -m pyflakes promythium_engine/ tests/ 2>&1 \
	          | grep "undefined name" || true); \
	 if [ -n "$$bad" ]; then printf '%s\n' "$$bad"; exit 1; fi; \
	 echo "  no undefined names"

security: $(TOOLS)/bin/semgrep $(TOOLS)/gitleaks
	@fail=0; \
	echo "== semgrep"; \
	$(TOOLS)/bin/semgrep scan --error --metrics=off --quiet \
	  --config p/python --config p/security-audit . || fail=1; \
	echo "== pip-audit"; \
	for layer in $(LAYERS); do \
	  $(TOOLS)/bin/pip-audit -s osv --no-deps --disable-pip $(AUDIT_IGNORE) \
	    -r requirements/$$layer.txt || fail=1; \
	done; \
	$(TOOLS)/bin/pip-audit -s osv -r requirements/web.txt || fail=1; \
	echo "== gitleaks"; \
	$(TOOLS)/gitleaks git . --redact --exit-code 1 || fail=1; \
	$(TOOLS)/gitleaks git . --staged --redact --exit-code 1 || fail=1; \
	test $$fail -eq 0 && echo "  clean" || { echo "  findings above"; exit 1; }

$(TOOLS)/bin/semgrep:
	@python3 -m venv $(TOOLS)
	@$(TOOLS)/bin/python -m pip -q install --upgrade pip
	@$(TOOLS)/bin/python -m pip -q install \
	  semgrep==$(SEMGREP_VERSION) pip-audit==$(PIP_AUDIT_VERSION) \
	  pyflakes==$(PYFLAKES_VERSION)

$(TOOLS)/bin/pyflakes: | $(TOOLS)/bin/semgrep
	@$(TOOLS)/bin/python -m pip -q install pyflakes==$(PYFLAKES_VERSION)

# Pinned by version and checksum: a release download can change under a tag.
$(TOOLS)/gitleaks:
	@mkdir -p $(TOOLS)
	@curl -fsSL -o $(TOOLS)/gitleaks.tar.gz \
	  "https://github.com/gitleaks/gitleaks/releases/download/v$(GITLEAKS_VERSION)/gitleaks_$(GITLEAKS_VERSION)_linux_x64.tar.gz"
	@echo "$(GITLEAKS_SHA256)  $(TOOLS)/gitleaks.tar.gz" | sha256sum -c -
	@tar -xzf $(TOOLS)/gitleaks.tar.gz -C $(TOOLS) gitleaks
