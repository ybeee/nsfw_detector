FROM public.ecr.aws/lambda/python:3.11

RUN yum install -y expat curl glibc && yum clean all

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt --target "${LAMBDA_TASK_ROOT}"

# Download the weights into this folder first (see README).
COPY open_nsfw_weights.h5 open_nsfw_weights_v_1.0.0.h5 ${LAMBDA_TASK_ROOT}/

COPY nsfw_model.py app.py ${LAMBDA_TASK_ROOT}/

CMD [ "app.lambda_handler" ]
