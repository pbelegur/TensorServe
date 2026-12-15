.PHONY: setup doctor dev test gpu benchmark
setup:
	python -m pip install -r requirements.txt
doctor:
	python scripts/doctor.py
dev:
	uvicorn app.main:app --host 127.0.0.1 --port 8000
test:
	python -m pytest -q
gpu:
	docker compose --profile gpu up --build
benchmark:
	python benchmarks/load_test.py
benchmark-inference:
	python benchmarks/inference_benchmark.py
benchmark-cuda:
	cmake -S cuda -B build/cuda && cmake --build build/cuda --config Release
test-gpu:
	ctest --test-dir build/cuda --output-on-failure
dashboards:
	docker compose --profile observability up -d
