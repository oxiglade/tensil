use serde_json::{json, Value};
use std::{fs, process::Command};

fn refused(hashes: Option<Value>, expected: &str) {
    let dir = std::env::temp_dir().join(format!("qwen4-{}", rand::random::<u64>()));
    fs::create_dir(&dir).unwrap();
    let mut model = json!({
        "source": {"repository":"test/model", "revision":"a".repeat(40)},
        "shards":["first", "second"], "tokenizer":"unused", "template":"unused",
        "context":32, "slots":1, "thinking":false, "int8_kv":true
    });
    if let Some(value) = hashes {
        model["source"]["sha256"] = value;
    }
    fs::write(dir.join("first"), b"abc").unwrap();
    fs::write(dir.join("second"), b"def").unwrap();
    fs::write(dir.join("model.json"), model.to_string()).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_qwen4-serving"))
        .current_dir(&dir)
        .args(["--serve", "model.json", "0", "first", "test"])
        .output()
        .unwrap();
    fs::remove_dir_all(dir).unwrap();
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && error.contains(expected),
        "{error}"
    );
}

#[test]
fn missing_shard_hashes() {
    refused(None, "missing field `sha256`");
}

#[test]
fn malformed_shard_hash() {
    refused(
        Some(json!(["0".repeat(64), "g".repeat(64)])),
        "invalid shard SHA-256",
    );
}

#[test]
fn wrong_second_shard() {
    let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    refused(Some(json!([abc, abc])), "wrong Qwen4 asset: second");
}
