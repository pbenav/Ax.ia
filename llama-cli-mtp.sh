
#-m  /home/rbord/models/Qwen3.5-4B-Q4_K_M.gguf  \
#-m  /home/rbord/models/Qwen3.5-9B-IQ4_XS.gguf  \
#-m  /home/rbord/models/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf  \

#  --spec-type draft-mtp \
#  --spec-draft-n-max 3 \

#  -mm /home/rbord/models/mmproj-BF16.gguf \
#  --image-min-tokens 1024 \


llama.cpp/build/bin/llama-cli \
  -m  /home/rbord/models/Qwen3.6-35B-A3B-UD-IQ4_NL-MTP.gguf \
  -ngl 999 \
  -cmoe \
  -sm layer \
  -mg 1 \
  -t 7 \
  -tb 6 \
  --temp 0.6 \
  --top-p 0.95 \
  --top-k 20 \
  --min-p 0.0 \
  --jinja \
  --presence-penalty 0.0 \
  --repeat-penalty 1.0 \
  --reasoning off \
  -b 512 \
  -ub 512 \
  --no-mmap \
  -c 131072 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --spec-type draft-mtp \
  --spec-draft-n-max 3 \
  -np 2 \
  --flash-attn on \

