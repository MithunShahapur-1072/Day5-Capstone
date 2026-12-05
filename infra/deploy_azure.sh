#!/usr/bin/env bash
# Provision + deploy EHCR to Azure Container Apps (Blob Storage, Cosmos DB, Azure Cache for Redis, ACR, Log Analytics).
#   az login && ./infra/deploy_azure.sh                (override defaults with env vars)
# Prints the live endpoint URL at the end - paste it into README.md ("Live endpoints").
set -euo pipefail
RG=${RG:-rg-ehcr-hackathon}; LOC=${LOC:-eastus}; SUFFIX=${SUFFIX:-$RANDOM}
ACR=${ACR:-acrehcr$SUFFIX}; STG=${STG:-stehcr$SUFFIX}; COSMOS=${COSMOS:-cosmos-ehcr-$SUFFIX}
REDIS=${REDIS:-redis-ehcr-$SUFFIX}; ENV=${ENV:-cae-ehcr}; APP=${APP:-ehcr-api}; IMAGE=ehcr:$(git rev-parse --short HEAD 2>/dev/null || echo latest)

az group create -n "$RG" -l "$LOC" -o none
az acr create -g "$RG" -n "$ACR" --sku Basic --admin-enabled true -o none
az storage account create -g "$RG" -n "$STG" -l "$LOC" --sku Standard_LRS -o none
STG_CONN=$(az storage account show-connection-string -g "$RG" -n "$STG" -o tsv)
az storage container create --connection-string "$STG_CONN" -n clinical-docs -o none
az storage blob upload-batch --connection-string "$STG_CONN" -d clinical-docs -s data/corpus -o none   # Step 1: raw clinical docs -> Blob

# Cosmos DB (NoSQL API) with the vector-search capability (DiskANN); containers are created by the app, partitioned by /hospital_tenant_id
az cosmosdb create -g "$RG" -n "$COSMOS" --locations regionName="$LOC" --capabilities EnableNoSQLVectorSearch -o none
az cosmosdb sql database create -g "$RG" -a "$COSMOS" -n ehcr --max-throughput 4000 -o none   # autoscale 400-4000 RU/s
COSMOS_EP=$(az cosmosdb show -g "$RG" -n "$COSMOS" --query documentEndpoint -o tsv)
COSMOS_KEY=$(az cosmosdb keys list -g "$RG" -n "$COSMOS" --query primaryMasterKey -o tsv)

az redis create -g "$RG" -n "$REDIS" -l "$LOC" --sku Basic --vm-size c0 -o none
REDIS_URL="rediss://:$(az redis list-keys -g "$RG" -n "$REDIS" --query primaryKey -o tsv)@$REDIS.redis.cache.windows.net:6380"

az acr build -r "$ACR" -t "$IMAGE" .                      # build the container in ACR (no local Docker needed)
az containerapp env create -g "$RG" -n "$ENV" -l "$LOC" -o none
ACR_USER=$(az acr credential show -n "$ACR" --query username -o tsv); ACR_PASS=$(az acr credential show -n "$ACR" --query passwords[0].value -o tsv)
ADMIN_TOKEN=${EHCR_ADMIN_TOKEN:-$(openssl rand -hex 16)}

az containerapp create -g "$RG" -n "$APP" --environment "$ENV" --image "$ACR.azurecr.io/$IMAGE" \
  --registry-server "$ACR.azurecr.io" --registry-username "$ACR_USER" --registry-password "$ACR_PASS" \
  --target-port 8000 --ingress external --cpu 1.0 --memory 2.0Gi --min-replicas 2 --max-replicas 20 \
  --scale-rule-name http-concurrency --scale-rule-type http --scale-rule-http-concurrency 60 \
  --secrets cosmos-key="$COSMOS_KEY" stg-conn="$STG_CONN" redis-url="$REDIS_URL" admin-token="$ADMIN_TOKEN" anthropic-key="${ANTHROPIC_API_KEY:-none}" \
  --env-vars COSMOS_ENDPOINT="$COSMOS_EP" COSMOS_KEY=secretref:cosmos-key AZURE_STORAGE_CONNECTION_STRING=secretref:stg-conn \
             REDIS_URL=secretref:redis-url EHCR_ADMIN_TOKEN=secretref:admin-token EHCR_INGEST_FROM_BLOB=1 WEB_CONCURRENCY=2 \
             EHCR_ENABLE_CHAOS="${EHCR_ENABLE_CHAOS:-0}" ${ANTHROPIC_API_KEY:+ANTHROPIC_API_KEY=secretref:anthropic-key} -o none

FQDN=$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)
echo "LIVE ENDPOINT: https://$FQDN"
echo "  UI:     https://$FQDN/            API docs: https://$FQDN/docs"
echo "  health: https://$FQDN/health      admin token: $ADMIN_TOKEN"
echo "Load tests:  k6 run -e BASE_URL=https://$FQDN tests/load/k6_stress_test.js"
echo "             jmeter -n -t tests/load/jmeter_plan.jmx -JHOST=$FQDN -JPORT=443 -JPROTOCOL=https -l tests/load/results/jmeter.jtl -e -o tests/load/results/jmeter_html"
