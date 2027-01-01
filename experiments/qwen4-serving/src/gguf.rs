use anyhow::{ensure, Context, Result};
use rlx_gguf::{bytes_for_public, GgmlType, GgufFile, MetaValue};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read};

pub struct Model {
    pub tensors: BTreeMap<String, Tensor>,
    pub ple: Ple,
}

pub struct Tensor {
    pub shard: usize,
    pub offset: u64,
    pub shape: Vec<u64>,
    pub kind: GgmlType,
    pub row_bytes: usize,
    pub bytes: u64,
}

pub struct Ple {
    pub eos_token_id: u32,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

// The parser assumes valid alignment and array lengths, so check the header first.
const HEADERS: [(usize, &str); 2] = [
    (
        11_006_560,
        "e166d71f786c7570b5a0b10f0178d61596c840cedbfce531d8129fc770c51482",
    ),
    (
        192,
        "32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad",
    ),
];

fn read_shard(
    mut file: &File,
    shard: usize,
    tensors: &mut BTreeMap<String, Tensor>,
) -> Result<GgufFile> {
    let (len, digest) = HEADERS[shard];
    let mut header = vec![0; len];
    file.read_exact(&mut header)?;
    ensure!(
        format!("{:x}", Sha256::digest(&header)) == digest,
        "unexpected UD-IQ2_XS header in shard {}",
        shard + 1
    );
    let gguf = GgufFile::header_from_bytes(&header)?;
    let mut entries: Vec<_> = gguf.tensors.values().collect();
    entries.sort_unstable_by_key(|t| t.offset);
    let mut end = gguf.data_offset();
    for t in entries {
        let offset = gguf.data_offset() + t.offset;
        ensure!(offset == end, "unexpected offset for {}", t.name);
        let row_bytes = bytes_for_public(t.dtype, t.shape[0]).context("unsupported GGML row")?;
        let shape: Vec<_> = t.shape.iter().map(|&d| d as u64).collect();
        let bytes = row_bytes as u64 * shape[1..].iter().product::<u64>();
        end = offset + bytes;
        tensors.insert(
            t.name.clone(),
            Tensor {
                shard,
                offset,
                shape,
                kind: t.dtype,
                row_bytes,
                bytes,
            },
        );
    }
    ensure!(
        end == file.metadata()?.len(),
        "shard {}: expected {end} bytes",
        shard + 1
    );
    Ok(gguf)
}

impl Model {
    pub fn read(files: &[File; 2]) -> io::Result<Self> {
        let mut tensors = BTreeMap::new();
        let first = read_shard(&files[0], 0, &mut tensors).map_err(io::Error::other)?;
        read_shard(&files[1], 1, &mut tensors).map_err(io::Error::other)?;
        let meta = first.metadata;
        let array = |key: &str| {
            meta[key]
                .as_array()
                .unwrap()
                .iter()
                .map(MetaValue::as_u64)
                .collect::<Option<Vec<_>>>()
                .unwrap()
        };
        let ple = Ple {
            eos_token_id: meta["qwen4exp.ple.eos_token_id"].as_u32().unwrap(),
            layer_multipliers: array("qwen4exp.ple.layer_multipliers"),
            head_offsets: array("qwen4exp.ple.head_offsets"),
            head_vocab_sizes: array("qwen4exp.ple.head_vocab_sizes"),
        };
        Ok(Self { tensors, ple })
    }
}
