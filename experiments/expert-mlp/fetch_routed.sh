#!/bin/bash
set -eu
umask 077
mkdir -p assets fixture
url=https://huggingface.co/openai/gpt-oss-20b/resolve/6cee5e81ee83917806bbde320786a8fb61efebee

for f in config.json tokenizer.json tokenizer_config.json model.safetensors.index.json; do
    curl -qfsSL --max-time 60 "$url/$f" -o "assets/$f"
done
range() {
    local shard=$1 start=$2 end=$3 dest=$4
    curl -qfsSL --max-time 540 -r "$start-$end" -D "$dest.http" \
        "$url/model-0000$shard-of-00002.safetensors?range=$start-$end" -o "$dest"
    test "$(stat -f %z "$dest")" -eq "$((end-start+1))"
    grep -qi "^content-range: bytes $start-$end/" "$dest.http"
    shasum -a 256 "$dest"
}
range 0 0 7 assets/header-0.len
range 2 0 7 assets/header-2.len
range 0 8 22247 assets/header-0.json
range 2 8 7575 assets/header-2.json
range 0 22248 53871399 assets/bf16.raw & a=$!
range 0 562128488 985142887 assets/packed.raw & b=$!
range 2 1158274456 2316541335 assets/embed.raw & c=$!
wait "$a"; wait "$b"; wait "$c"
shasum -a 256 -c <<'HASHES'
53445a81554ad19f89d218c5e9469973f530aa3244d92cefff640f2bd7db2eb2  assets/bf16.raw
789bc358cc1b1cd129b3fba6b953f43009d23bd5e5a818ad4b800dbee0e9f823  assets/packed.raw
e23d7f4e1faa2d535523df0a86512dfc31404edf0fa3092d52666f2dc71242af  assets/embed.raw
HASHES
