fn main() {
    let dsp_dir = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "/data/local/tmp/aegon".to_string());
    let report = aegon_probe::run_all_probes(&dsp_dir);
    print!("{report}");
}
