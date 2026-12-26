use super::*;

#[derive(Debug, Clone)]
pub struct TrunkHessMeta {
    pub version: u32,
    pub format: String,
    pub model: String,
    pub tokens: usize,
    pub docs: usize,
    pub layers: usize,
    pub first_moe_layer: usize,
    pub hidden: usize,
    pub attn_o_cols: usize,
    pub dense_inter: usize,
    pub shared_inter: usize,
    pub arch: String,
    pub extra: std::collections::BTreeMap<String, String>,
}

impl TrunkHessMeta {
    pub fn load(dir: &Path) -> Result<Self, String> {
        let meta_path = dir.join("meta.txt");
        let text = std::fs::read_to_string(&meta_path)
            .map_err(|e| format!("read {}: {e}", meta_path.display()))?;
        let mut version: Option<u32> = None;
        let mut format = String::new();
        let mut model = String::new();
        let mut tokens: Option<usize> = None;
        let mut docs: Option<usize> = None;
        let mut layers: Option<usize> = None;
        let mut first_moe_layer: Option<usize> = None;
        let mut hidden: Option<usize> = None;
        let mut attn_o_cols: Option<usize> = None;
        let mut dense_inter: Option<usize> = None;
        let mut shared_inter: Option<usize> = None;
        let mut arch = String::from("gqa_dense");
        let mut extra = std::collections::BTreeMap::new();

        for (lineno, raw) in text.lines().enumerate() {
            let line = raw.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return Err(format!(
                    "{}:{}: expected key=value",
                    meta_path.display(),
                    lineno + 1
                ));
            };
            let k = k.trim();
            let v = v.trim();
            let parse_u = |name: &str| -> Result<usize, String> {
                v.parse::<usize>().map_err(|_| {
                    format!("{}:{}: invalid {name}='{v}'", meta_path.display(), lineno + 1)
                })
            };
            match k {
                "version" => {
                    version = Some(v.parse::<u32>().map_err(|_| {
                        format!("{}:{}: invalid version='{v}'", meta_path.display(), lineno + 1)
                    })?);
                }
                "format" => format = v.to_string(),
                "model" => model = v.to_string(),
                "tokens" => tokens = Some(parse_u("tokens")?),
                "docs" => docs = Some(parse_u("docs")?),
                "layers" => layers = Some(parse_u("layers")?),
                "first_moe_layer" => first_moe_layer = Some(parse_u("first_moe_layer")?),
                "hidden" => hidden = Some(parse_u("hidden")?),
                "attn_o_cols" => attn_o_cols = Some(parse_u("attn_o_cols")?),
                "dense_inter" => dense_inter = Some(parse_u("dense_inter")?),
                "shared_inter" => shared_inter = Some(parse_u("shared_inter")?),
                "arch" => arch = v.to_string(),
                _ => {
                    extra.insert(k.to_string(), v.to_string());
                }
            }
        }

        let version = version.ok_or_else(|| format!("{}: missing version", meta_path.display()))?;
        if version != 1 {
            return Err(format!(
                "{}: unsupported trunk_hess version {version} (expected 1)",
                meta_path.display()
            ));
        }
        if format != "triu_f64_le" {
            return Err(format!(
                "{}: unsupported trunk_hess format '{format}' (expected 'triu_f64_le')",
                meta_path.display()
            ));
        }
        let tokens = tokens.ok_or_else(|| format!("{}: missing tokens", meta_path.display()))?;
        let docs = docs.unwrap_or(0);
        let layers = layers.ok_or_else(|| format!("{}: missing layers", meta_path.display()))?;
        let first_moe_layer = first_moe_layer.unwrap_or(layers);
        let hidden = hidden.ok_or_else(|| format!("{}: missing hidden", meta_path.display()))?;
        if !matches!(arch.as_str(), "gqa_dense" | "qwen35" | "gemma4") {
            return Err(format!(
                "{}: unsupported trunk_hess arch '{arch}' (expected gqa_dense, qwen35, or gemma4)",
                meta_path.display()
            ));
        }
        let attn_o_cols = match (attn_o_cols, arch.as_str()) {
            (Some(v), _) => v,
            (None, "gqa_dense") => {
                return Err(format!("{}: missing attn_o_cols", meta_path.display()));
            }
            (None, _) => 0,
        };
        let dense_inter = dense_inter.unwrap_or(0);
        let shared_inter = shared_inter.unwrap_or(0);
        if tokens == 0 || layers == 0 || hidden == 0 || (arch == "gqa_dense" && attn_o_cols == 0) {
            return Err(format!("{}: zero dimension/tokens in trunk_hess meta", meta_path.display()));
        }
        Ok(Self {
            version,
            format,
            model,
            tokens,
            docs,
            layers,
            first_moe_layer,
            hidden,
            attn_o_cols,
            dense_inter,
            shared_inter,
            arch,
            extra,
        })
    }

    pub fn extra_usize(&self, key: &str) -> Result<Option<usize>, String> {
        match self.extra.get(key) {
            None => Ok(None),
            Some(v) => v
                .parse::<usize>()
                .map(Some)
                .map_err(|_| format!("trunk_hess meta: invalid {key}='{v}'")),
        }
    }

    pub fn validate_arch(&self, arch: &str, num_layers: usize, hidden: usize) -> Result<(), String> {
        if self.arch != arch {
            return Err(format!("trunk_hess arch '{}' != model arch '{arch}'", self.arch));
        }
        if self.layers != num_layers {
            return Err(format!(
                "trunk_hess layers {} != model layers {num_layers}",
                self.layers
            ));
        }
        if self.hidden != hidden {
            return Err(format!("trunk_hess hidden {} != model hidden {hidden}", self.hidden));
        }
        Ok(())
    }

    pub fn validate_gqa_dense(
        &self,
        num_layers: usize,
        first_moe_layer: usize,
        hidden: usize,
        attn_o_cols: usize,
        dense_inter: usize,
        shared_inter: usize,
    ) -> Result<(), String> {
        if self.arch != "gqa_dense" {
            return Err(format!("trunk_hess arch '{}' != model arch 'gqa_dense'", self.arch));
        }
        if self.layers != num_layers {
            return Err(format!(
                "trunk_hess layers {} != model layers {num_layers}",
                self.layers
            ));
        }
        if self.first_moe_layer != first_moe_layer {
            return Err(format!(
                "trunk_hess first_moe_layer {} != model first_moe_layer {first_moe_layer}",
                self.first_moe_layer
            ));
        }
        if self.hidden != hidden {
            return Err(format!(
                "trunk_hess hidden {} != model hidden {hidden}",
                self.hidden
            ));
        }
        if self.attn_o_cols != attn_o_cols {
            return Err(format!(
                "trunk_hess attn_o_cols {} != model attn_o_cols {attn_o_cols}",
                self.attn_o_cols
            ));
        }
        if first_moe_layer > 0 && self.dense_inter != dense_inter {
            return Err(format!(
                "trunk_hess dense_inter {} != model intermediate_size {dense_inter}",
                self.dense_inter
            ));
        }
        if shared_inter > 0 && self.shared_inter != shared_inter {
            return Err(format!(
                "trunk_hess shared_inter {} != model shared_intermediate {shared_inter}",
                self.shared_inter
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct TrunkHessDir {
    pub dir: PathBuf,
    pub meta: TrunkHessMeta,
}

impl TrunkHessDir {
    pub fn open(calib_or_hess_dir: &Path) -> Result<Self, String> {
        let sub = calib_or_hess_dir.join("trunk_hess");
        let dir = if sub.join("meta.txt").is_file() {
            sub
        } else {
            calib_or_hess_dir.to_path_buf()
        };
        let meta = TrunkHessMeta::load(&dir)?;
        Ok(Self { dir, meta })
    }

    pub fn attn_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.attn_in.triu.f64"))
    }
    pub fn attn_o_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.attn_o_in.triu.f64"))
    }
    pub fn mlp_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.mlp_in.triu.f64"))
    }
    pub fn mlp_down_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.mlp_down_in.triu.f64"))
    }
    pub fn shared_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.shared_in.triu.f64"))
    }
    pub fn shared_down_in_path(&self, layer: usize) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.shared_down_in.triu.f64"))
    }
    pub fn lm_head_in_path(&self) -> PathBuf {
        self.dir.join("lm_head_in.triu.f64")
    }
    pub fn layer_path(&self, layer: usize, key: &str) -> PathBuf {
        self.dir.join(format!("layer{layer:02}.{key}.triu.f64"))
    }

    pub fn load_hinv_chol_with_mult(
        &self,
        path: &Path,
        cols: usize,
        had_log2: u32,
        damp_ratio: f64,
        num_threads: usize,
    ) -> Result<(Vec<f32>, f64), String> {
        let mut h = load_triu_f64_hessian(path, cols)?;
        if had_log2 > 0 {
            rotate_hessian_fwht_f64(&mut h, cols, had_log2)?;
        }
        try_compute_hinv_chol_parallel(&h, cols, damp_ratio, num_threads).map_err(|reason| {
            format!(
                "trunk Hessian '{}' cannot be factorized: {reason}",
                path.display()
            )
        })
    }

    pub fn load_hinv_chol(
        &self,
        path: &Path,
        cols: usize,
        had_log2: u32,
        damp_ratio: f64,
        num_threads: usize,
    ) -> Result<Vec<f32>, String> {
        let (u, mult) =
            self.load_hinv_chol_with_mult(path, cols, had_log2, damp_ratio, num_threads)?;
        if mult > 1.0 {
            eprintln!(
                "WARNING: trunk Hessian '{}' required escalated damping {:.4} ({:.0}x base {:.4})",
                path.display(),
                damp_ratio * mult,
                mult,
                damp_ratio
            );
        }
        Ok(u)
    }
}

pub fn load_triu_f64_hessian(path: &Path, cols: usize) -> Result<Vec<f64>, String> {
    let expected_elems = cols
        .checked_mul(cols + 1)
        .map(|v| v / 2)
        .ok_or_else(|| format!("cols={cols} overflow"))?;
    let expected_bytes = expected_elems
        .checked_mul(8)
        .ok_or_else(|| format!("cols={cols} byte size overflow"))?;
    let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", path.display()))?
        .len() as usize;
    if file_len != expected_bytes {
        return Err(format!(
            "{}: size {} != expected {} bytes for triu_f64_le cols={cols}",
            path.display(),
            file_len,
            expected_bytes
        ));
    }

    let mut h = vec![0.0f64; cols * cols];
    let mut row_bytes = vec![0u8; cols * 8];
    for i in 0..cols {
        let count = cols - i;
        let rb = &mut row_bytes[..count * 8];
        file.read_exact(rb)
            .map_err(|e| format!("read {} row {i}: {e}", path.display()))?;
        for k in 0..count {
            let j = i + k;
            let v = f64::from_le_bytes(rb[k * 8..k * 8 + 8].try_into().unwrap());
            h[i * cols + j] = v;
            h[j * cols + i] = v;
        }
    }
    Ok(h)
}

pub fn write_triu_f64_hessian(path: &Path, h: &[f64], cols: usize) -> Result<(), String> {
    use std::io::Write as _;
    if h.len() != cols * cols {
        return Err(format!("h.len() {} != cols*cols {}", h.len(), cols * cols));
    }
    let mut f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut row_bytes = vec![0u8; cols * 8];
    for i in 0..cols {
        let count = cols - i;
        let rb = &mut row_bytes[..count * 8];
        for k in 0..count {
            let j = i + k;
            let v = 0.5 * (h[i * cols + j] + h[j * cols + i]);
            rb[k * 8..k * 8 + 8].copy_from_slice(&v.to_le_bytes());
        }
        f.write_all(rb)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
    }
    Ok(())
}

pub fn fwht_inplace_f64(x: &mut [f64], log2_block: u32) {
    if log2_block == 0 {
        return;
    }
    let blk = 1usize << log2_block;
    debug_assert_eq!(x.len() % blk, 0);
    let scale = 1.0 / (blk as f64).sqrt();
    for chunk in x.chunks_exact_mut(blk) {
        let mut h = 1usize;
        while h < blk {
            let step = h << 1;
            let mut i = 0usize;
            while i < blk {
                for j in i..i + h {
                    let a = chunk[j];
                    let b = chunk[j + h];
                    chunk[j] = a + b;
                    chunk[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
}

pub fn rotate_hessian_fwht_f64(h: &mut [f64], cols: usize, had_log2: u32) -> Result<(), String> {
    if had_log2 == 0 {
        return Ok(());
    }
    let blk = 1usize << had_log2;
    if !cols.is_multiple_of(blk) {
        return Err(format!(
            "rotate_hessian_fwht_f64: cols={cols} not divisible by block size {blk} (had_log2={had_log2})"
        ));
    }
    if h.len() != cols * cols {
        return Err(format!(
            "rotate_hessian_fwht_f64: h.len() {} != cols*cols {}",
            h.len(),
            cols * cols
        ));
    }
    for i in 0..cols {
        fwht_inplace_f64(&mut h[i * cols..(i + 1) * cols], had_log2);
    }
    for i in 0..cols {
        for j in (i + 1)..cols {
            h.swap(i * cols + j, j * cols + i);
        }
    }
    for i in 0..cols {
        fwht_inplace_f64(&mut h[i * cols..(i + 1) * cols], had_log2);
    }
    for i in 0..cols {
        for j in (i + 1)..cols {
            let v = 0.5 * (h[i * cols + j] + h[j * cols + i]);
            h[i * cols + j] = v;
            h[j * cols + i] = v;
        }
    }
    Ok(())
}
