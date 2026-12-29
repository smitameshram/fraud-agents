.PHONY: install alerts test lint eval api
install: ; pip install -e ".[dev]"
alerts:  ; python -m fraud_agents.detection
test:    ; pytest -q
lint:    ; ruff check . && cfn-lint template.yaml infra/bootstrap.yaml
eval:    ; python evals/run_eval.py
api:     ; uvicorn fraud_agents.api:app --reload
