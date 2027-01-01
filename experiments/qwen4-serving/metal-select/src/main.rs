use qwen4_metal_select::{index_scores_source, sparse_rows_source};

fn main() {
    match std::env::args().nth(1).as_deref() {
        None | Some("sparse_rows") => print!("{}", sparse_rows_source()),
        Some("index_scores") => print!("{}", index_scores_source()),
        _ => panic!("expected index_scores or sparse_rows"),
    }
}
