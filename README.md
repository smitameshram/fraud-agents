# Fraud investigation agents

Three LLM agents (investigator, reviewer, reporter) work through bank fraud alerts. Plain-code guardrails check every
figure they write, and a person approves anything high impact. Python, LangGraph, Amazon Bedrock, Lambda, SQS,
DynamoDB, deployed by GitHub Actions. All data is synthetic.

```
alert -> investigate -> fact check -> review -> report -> policy -> act
              ^------- problems --------'                   |
                                                            '-> person decides -> act
```

## Run it locally (Python 3.12 or newer, no AWS needed)

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m fraud_agents.detection                          # build the alert queue
python -m fraud_agents.cli AL-020                         # a false alarm, closed by policy
python -m fraud_agents.cli AL-001 --fault bad_number      # a made-up figure is caught and fixed
pytest -q                                                 # tests, including the AWS path on fake AWS
python evals/run_eval.py                                  # scores against ground truth
uvicorn fraud_agents.api:app --reload                     # http://127.0.0.1:8000/docs, key: local-analyst
```

By default a **scripted stand-in** plays the model, so everything above is free and repeatable. Its perfect score
proves the pipeline works. It is not a model result. For a real model:

- **Gemini:** create a key at https://aistudio.google.com/apikey, put it in the `GEMINI_API_KEY` environment variable, then add
  `--gemini` (CLI) or `--llm gemini` (evaluation). Synthetic data only: Google may use free-tier content to improve its products.
- **Bedrock:** install the AWS CLI (2.32 or newer), run `aws login`, then add `--bedrock` or `--llm bedrock`.

The Bedrock model runs in `us-east-1` even though the stack is in Mumbai, because new accounts often start with a zero Bedrock quota in
some regions. Change `BEDROCK_REGION` and `MODEL_ID` together, for example `ap-south-1` with `global.amazon.nova-2-lite-v1:0`.

## Speed, caching and memory

| Technique | Where | Turn it off or tune it |
|---|---|---|
| Prompt cache for the investigator's growing conversation | `llm.py`, `with_cache_points` | `PROMPT_CACHE=0` |
| Prefetch of facts every case needs | `tools.py`, `prefetch` | `PREFETCH=0` |
| Tools requested together run in parallel | `agents.py`, `investigate` | |
| No model-written report for cases that close themselves | `graph.py`, `report` | |
| Tool result cache, keyed by alert and time | `tools.py`, `ToolCache` | |
| Several cases at once | `template.yaml`, `WorkerConcurrency` | `--workers` in the evaluation |
| Long-term memory of human decisions | `memory.py` | delete `.case_memory.json` |

Practise measuring for free: `SCRIPTED_LATENCY_MS=300 python evals/run_eval.py --workers 4`

## Deploy (region ap-south-1)

1. Create a **new** GitHub repository called `fraud-agents` and push this folder to `main`. The tests run; the deploy job is skipped.
2. Find two numbers: the first `id` at `https://api.github.com/users/YOUR_NAME` and at
   `https://api.github.com/repos/YOUR_NAME/fraud-agents` (public repositories; for a private one use `gh api repos/YOUR_NAME/fraud-agents --jq .id`).
3. AWS console, region Mumbai: CloudFormation > Create stack > upload `infra/bootstrap.yaml`. Fill in the names, the two
   IDs and your email. Copy `DeployRoleArn` from the Outputs tab.
4. GitHub > Settings > Secrets and variables > Actions. Add the **variable** `AWS_ROLE_ARN`, and the **secrets** `ANALYST_KEY`
   and `APPROVER_KEY`. Make each key with `python -c "import secrets; print(secrets.token_urlsafe(24))"`.
   No Bedrock quota yet? Add the variable `LLM_PROVIDER` with the value `gemini` and the secret `GEMINI_API_KEY`, or the value `scripted` for no model at all.
5. Actions > ci-cd > Re-run all jobs. The run summary shows the API address.
6. Actions > model-eval > Run workflow, for the real model's score.

If AWS login fails with "Not authorized to perform sts:AssumeRoleWithWebIdentity", the names or IDs in step 3 do not match.
Repositories created before 15 July 2026 use the older token format without IDs, so use a new one.

## Remove everything

`sam delete --stack-name fraud-agents --region ap-south-1`, then delete the bootstrap stack. Without the SAM CLI: delete the
`fraud-agents` stack in the console, empty and delete its two ECR repositories, then delete the companion stack
and the bootstrap stack.

## Where things are

| Module | Files | What it does |
|---|---|---|
| 1 Detection | `data.py`, `detection.py` | Synthetic bank, rules, Isolation Forest, alert queue |
| 2 Tools | `tools.py` | Four read-only tools, limited to the case and to the past |
| 3 Guardrails | `guardrails.py` | Output shapes, fact checker, injection check, policy gate |
| 4 Agents | `llm.py`, `agents.py` | Bedrock client, tool loop, prompts, token budget |
| 5 Workflow and evaluation | `graph.py`, `evals/` | LangGraph order, loops, pause for a person; scoring |
| 6 Service and cloud | `store.py`, `memory.py`, `service.py`, `api.py`, `lambdas.py`, `template.yaml`, `infra/`, `.github/` | API, queue, worker, deployment |

## Known limits

- The fraud patterns are invented and clean. Real fraud is messier, so do not read the scores as bank performance.
- The fact checker proves a figure exists in the cited evidence, not that the sentence uses it correctly. That is the reviewer's job.
- The prompt cache follows the AWS documentation but has not been run against the live model yet. Compare a model-eval run with and without it.
- Actions are simulated. API keys stand in for real sign-in (use Cognito or company SSO).
- The deploy role is broad (PowerUser plus role management for this stack). Narrow it or add a permissions boundary before real use.
- The model runs in US regions. That is fine for synthetic data, not for customer data.
