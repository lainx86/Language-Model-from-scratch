export UV_CACHE_DIR := $(CURDIR)/.uv-cache
PY = .venv/bin/python
.PHONY: setup doctor test prepare-data benchmark train evaluate generate
setup:
	uv venv --allow-existing --python 3.12.13 .venv
	test -f requirements.txt || uv pip compile requirements.in --torch-backend=cu128 --generate-hashes -o requirements.txt
	uv pip sync requirements.txt --torch-backend=cu128 --require-hashes
	uv pip check
doctor:
	$(PY) -m indolm doctor
test:
	$(PY) -m unittest discover -s tests -v
prepare-data:
	$(PY) -m indolm data download
	$(PY) -m indolm data prepare
	$(PY) -m indolm tokenizer train
	$(PY) -m indolm data tokenize
	$(PY) -m indolm data validate
benchmark train evaluate generate:
	$(PY) -m indolm $@ $(ARGS)

.PHONY: report export
report:
	$(PY) -c 'from indolm.report import report; report()'
export:
	$(PY) -m indolm export $(ARGS)
