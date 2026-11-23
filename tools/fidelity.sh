#!/usr/bin/env bash
# Fidelity against upstream llama.cpp over several prompts (last-token next-token distribution).
# usage: tools/fidelity.sh MODEL.gguf [extra inkling args...]
# needs: /tmp/ref_logits (tools/ref_logits.cpp built against llama.cpp), build/inkling
# Prints per prompt: ours vs llama.cpp CPU, ours vs llama.cpp Vulkan, and llama.cpp CPU vs Vulkan (noise floor).
set -euo pipefail
M=$1; shift
D=${FIDELITY_DIR:-/tmp/fidelity}
mkdir -p "$D"
here=$(cd "$(dirname "$0")" && pwd)
prompts=(
  "The keeper, an old man named"
  "To compute the determinant of a 3x3 matrix, you first"
  "In 1492, Columbus sailed across the Atlantic and"
  "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot ="
)
i=0
for p in "${prompts[@]}"; do
  i=$((i + 1))
  printf '%s' "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Continue the text.<|end_message|><|message_model|><|content_text|>$(printf '%b' "$p")" > "$D/p$i.txt"
  key=$(basename "$M").p$i
  ./build/inkling -m "$M" --raw -f "$D/p$i.txt" --tokens > "$D/$key.ids"
  [ -f "$D/$key.cpu" ] || GGML_VK_VISIBLE_DEVICES=none /tmp/ref_logits "$M" 0 "$D/$key.cpu" < "$D/$key.ids" > /dev/null 2>&1
  [ -f "$D/$key.vk" ] || /tmp/ref_logits "$M" 99 "$D/$key.vk" < "$D/$key.ids" > /dev/null 2>&1
  ./build/inkling -m "$M" --raw -f "$D/p$i.txt" --logits "$D/$key.ours" "$@" > /dev/null 2>&1
  echo "prompt $i ($(wc -w < "$D/$key.ids") tokens)"
  echo -n "  ours vs cpu : "; python3 "$here/cmp_logits.py" "$D/$key.cpu" "$D/$key.ours"
  echo -n "  ours vs vk  : "; python3 "$here/cmp_logits.py" "$D/$key.vk" "$D/$key.ours"
  echo -n "  cpu  vs vk  : "; python3 "$here/cmp_logits.py" "$D/$key.cpu" "$D/$key.vk"
done
