.PHONY: test benchmark serve seed docker
test:
	python3 -m unittest discover -s tests -v
benchmark:
	python3 -m mca_x.benchmark
seed:
	python3 -m mca_x seed
serve:
	MCA_X_AUTH_DISABLED=1 python3 -m mca_x serve --seed
docker:
	docker compose up --build
