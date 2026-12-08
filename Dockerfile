FROM vllm/vllm-openai@sha256:5db74326d369be645e368454e81e0fd46e5bc0b383996254838bd776ebcd88ae
LABEL org.opencontainers.image.title="Measured Qwen4 sm80 recipe" \
      org.opencontainers.image.source="https://github.com/aotd1/vllm-qwen4-a100" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY recipes/server-args.json /opt/qwen4-a100-recipe/server-args.json
COPY serve/launch.py /opt/qwen4-a100-recipe/launch.py
ENTRYPOINT ["python3", "/opt/qwen4-a100-recipe/launch.py"]
