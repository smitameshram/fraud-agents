FROM public.ecr.aws/lambda/python:3.13
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/fraud_agents ${LAMBDA_TASK_ROOT}/fraud_agents
CMD ["fraud_agents.lambdas.api_handler"]
