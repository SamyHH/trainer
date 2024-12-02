.DEFAULT_GOAL := default

run_api:
	uvicorn trainer.api.fast:app --reload

ML_DIR=~/.trainer/mlops
reset_local_files:
	rm -rf ${ML_DIR}
	mkdir -p ~/.trainer/mlops/data/
	mkdir ~/.trainer/mlops/data/raw
	mkdir ~/.trainer/mlops/data/processed
	mkdir ~/.trainer/mlops/training_outputs
	mkdir ~/.trainer/mlops/training_outputs/metrics
	mkdir ~/.trainer/mlops/training_outputs/models
	mkdir ~/.trainer/mlops/training_outputs/params
