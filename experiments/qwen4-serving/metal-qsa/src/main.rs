fn main() {
    for (name, source) in metal_qsa::sources() {
        std::fs::write(format!("{name}.metal"), source).unwrap();
    }
}
