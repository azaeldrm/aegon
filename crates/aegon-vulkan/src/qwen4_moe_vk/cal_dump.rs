//! Debug-only binary calibration dump writer for Qwen4 MoE (`AEGON_CAL_DUMP=<dir>`).
//!
//! Writes per-layer binary streams matching `calib-format.md`:
//! - `layer{L:02}.x.f16`: `N × hidden` little-endian IEEE f16 (pre-Hadamard `mixed_in`).
//! - `layer{L:02}.eid.u8`: `N × topk` u8 expert ids in runtime top-k order.
//! - `layer{L:02}.w.f16`: `N × topk` little-endian IEEE f16 normalized routing weights.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

use aegon_core::quant::f32_to_f16;

const X_BUF_BYTES: usize = 64 * 1024;
const EID_BUF_BYTES: usize = 8 * 1024;
const W_BUF_BYTES: usize = 16 * 1024;

pub(crate) struct CalDumpWriter {
    num_layers: usize,
    hidden_size: usize,
    top_k: usize,
    x_files: Vec<BufWriter<File>>,
    eid_files: Vec<BufWriter<File>>,
    w_files: Vec<BufWriter<File>>,
    x_scratch: Vec<u8>,
    eid_scratch: Vec<u8>,
    w_scratch: Vec<u8>,
    tokens_per_layer: Vec<u64>,
}

impl CalDumpWriter {
    pub(crate) fn create(
        dir: &Path,
        num_layers: usize,
        hidden_size: usize,
        top_k: usize,
        num_experts: usize,
    ) -> Result<Self, String> {
        if num_experts > 256 {
            return Err(format!(
                "AEGON_CAL_DUMP: num_experts={num_experts} exceeds u8 eid capacity (256)"
            ));
        }
        fs::create_dir_all(dir)
            .map_err(|e| format!("AEGON_CAL_DUMP: create_dir_all {}: {e}", dir.display()))?;

        let mut x_files = Vec::with_capacity(num_layers);
        let mut eid_files = Vec::with_capacity(num_layers);
        let mut w_files = Vec::with_capacity(num_layers);

        for l in 0..num_layers {
            let x_path = dir.join(format!("layer{l:02}.x.f16"));
            let eid_path = dir.join(format!("layer{l:02}.eid.u8"));
            let w_path = dir.join(format!("layer{l:02}.w.f16"));

            let xf = File::create(&x_path)
                .map_err(|e| format!("AEGON_CAL_DUMP: create {}: {e}", x_path.display()))?;
            let ef = File::create(&eid_path)
                .map_err(|e| format!("AEGON_CAL_DUMP: create {}: {e}", eid_path.display()))?;
            let wf = File::create(&w_path)
                .map_err(|e| format!("AEGON_CAL_DUMP: create {}: {e}", w_path.display()))?;

            x_files.push(BufWriter::with_capacity(X_BUF_BYTES, xf));
            eid_files.push(BufWriter::with_capacity(EID_BUF_BYTES, ef));
            w_files.push(BufWriter::with_capacity(W_BUF_BYTES, wf));
        }

        Ok(Self {
            num_layers,
            hidden_size,
            top_k,
            x_files,
            eid_files,
            w_files,
            x_scratch: vec![0u8; hidden_size * 2],
            eid_scratch: vec![0u8; top_k],
            w_scratch: vec![0u8; top_k * 2],
            tokens_per_layer: vec![0u64; num_layers],
        })
    }

    pub(crate) fn record_token(
        &mut self,
        layer: usize,
        x_f32: &[f32],
        selected: &[(usize, f32)],
        weight_scale: f32,
    ) -> Result<(), String> {
        if layer >= self.num_layers {
            return Err(format!(
                "AEGON_CAL_DUMP: layer {layer} out of range (num_layers={})",
                self.num_layers
            ));
        }
        if x_f32.len() != self.hidden_size {
            return Err(format!(
                "AEGON_CAL_DUMP: x len {} != hidden_size {}",
                x_f32.len(),
                self.hidden_size
            ));
        }
        if selected.len() != self.top_k {
            return Err(format!(
                "AEGON_CAL_DUMP: selected len {} != top_k {}",
                selected.len(),
                self.top_k
            ));
        }

        for (i, &v) in x_f32.iter().enumerate() {
            let bits = f32_to_f16(v).to_le_bytes();
            self.x_scratch[2 * i] = bits[0];
            self.x_scratch[2 * i + 1] = bits[1];
        }
        self.x_files[layer]
            .write_all(&self.x_scratch)
            .map_err(|e| format!("AEGON_CAL_DUMP: write layer{layer:02}.x.f16: {e}"))?;

        for (k, &(eid, w_raw)) in selected.iter().enumerate() {
            self.eid_scratch[k] = eid as u8;
            let w_bits = f32_to_f16(w_raw * weight_scale).to_le_bytes();
            self.w_scratch[2 * k] = w_bits[0];
            self.w_scratch[2 * k + 1] = w_bits[1];
        }
        self.eid_files[layer]
            .write_all(&self.eid_scratch)
            .map_err(|e| format!("AEGON_CAL_DUMP: write layer{layer:02}.eid.u8: {e}"))?;
        self.w_files[layer]
            .write_all(&self.w_scratch)
            .map_err(|e| format!("AEGON_CAL_DUMP: write layer{layer:02}.w.f16: {e}"))?;

        self.tokens_per_layer[layer] += 1;
        Ok(())
    }

    pub(crate) fn flush(&mut self) -> Result<(), String> {
        for l in 0..self.num_layers {
            self.x_files[l]
                .flush()
                .map_err(|e| format!("AEGON_CAL_DUMP: flush layer{l:02}.x.f16: {e}"))?;
            self.eid_files[l]
                .flush()
                .map_err(|e| format!("AEGON_CAL_DUMP: flush layer{l:02}.eid.u8: {e}"))?;
            self.w_files[l]
                .flush()
                .map_err(|e| format!("AEGON_CAL_DUMP: flush layer{l:02}.w.f16: {e}"))?;
        }
        Ok(())
    }

    pub(crate) fn tokens_per_layer(&self) -> &[u64] {
        &self.tokens_per_layer
    }
}

impl Drop for CalDumpWriter {
    fn drop(&mut self) {
        let _ = self.flush();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aegon_core::quant::f16_to_f32;

    #[test]
    fn cal_dump_roundtrip_all_layers() {
        let dir = std::env::temp_dir().join(format!(
            "aegon_cal_dump_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let num_layers = 40;
        let hidden = 8;
        let top_k = 4;
        {
            let mut w = CalDumpWriter::create(&dir, num_layers, hidden, top_k, 256)
                .expect("create CalDumpWriter");
            for tok in 0..3usize {
                for l in 0..num_layers {
                    let x: Vec<f32> = (0..hidden)
                        .map(|d| ((l as f32) * 0.25) - ((tok as f32) * 0.5) + (d as f32) * 0.125)
                        .collect();
                    let sel = [
                        ((l + tok) % 256, 0.4),
                        ((l + tok + 7) % 256, 0.3),
                        ((l + tok + 19) % 256, 0.2),
                        ((l + tok + 200) % 256, 0.1),
                    ];
                    // Test weight_scale != 1.0 (matches run_batch_chunk path)
                    w.record_token(l, &x, &sel, 0.5).expect("record_token");
                }
            }
            w.flush().expect("flush");
            assert_eq!(w.tokens_per_layer(), &vec![3u64; num_layers]);
        }

        // Verify layer 00 and layer 39 files, sizes, and exact contents
        for &l in &[0usize, 20, 39] {
            let x_bytes = fs::read(dir.join(format!("layer{l:02}.x.f16"))).unwrap();
            let eid_bytes = fs::read(dir.join(format!("layer{l:02}.eid.u8"))).unwrap();
            let w_bytes = fs::read(dir.join(format!("layer{l:02}.w.f16"))).unwrap();
            assert_eq!(x_bytes.len(), 3 * hidden * 2);
            assert_eq!(eid_bytes.len(), 3 * top_k);
            assert_eq!(w_bytes.len(), 3 * top_k * 2);

            for tok in 0..3usize {
                for d in 0..hidden {
                    let off = (tok * hidden + d) * 2;
                    let bits = u16::from_le_bytes([x_bytes[off], x_bytes[off + 1]]);
                    let expected = ((l as f32) * 0.25) - ((tok as f32) * 0.5) + (d as f32) * 0.125;
                    assert!(
                        (f16_to_f32(bits) - expected).abs() < 1e-2,
                        "layer {l} tok {tok} d {d}: got {} expected {expected}",
                        f16_to_f32(bits)
                    );
                }
                assert_eq!(eid_bytes[tok * top_k], ((l + tok) % 256) as u8);
                assert_eq!(eid_bytes[tok * top_k + 3], ((l + tok + 200) % 256) as u8);
                let w0_off = (tok * top_k) * 2;
                let w0 = f16_to_f32(u16::from_le_bytes([w_bytes[w0_off], w_bytes[w0_off + 1]]));
                assert!((w0 - 0.2).abs() < 1e-3);
            }
        }

        let _ = fs::remove_dir_all(&dir);
    }
}
