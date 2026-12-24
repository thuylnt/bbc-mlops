.PHONY: help up down logs ps

COMPOSE = docker compose

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-8s %s\n", $$1, $$2}'

up: ## Start the MLflow server in Docker (http://127.0.0.1:5000)
	$(COMPOSE) up -d --build

down: ## Stop the MLflow server (the runs stay in the Docker volume)
	$(COMPOSE) down

logs: ## Follow the logs of the MLflow server
	$(COMPOSE) logs -f --tail=100

ps: ## Show whether the MLflow server is running
	$(COMPOSE) ps
