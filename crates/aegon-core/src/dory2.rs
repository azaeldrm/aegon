use crate::json::{JsonValue, parse_json};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dory2LayerKind {
    Gdp,
    Attention,
    Mlp,
}

impl Dory2LayerKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Gdp => "gdp",
            Self::Attention => "attention",
            Self::Mlp => "mlp",
        }
    }

    pub fn from_json_str(s: &str) -> Result<Self, String> {
        match s {
            "gdp" | "linear_attention" => Ok(Self::Gdp),
            "attention" | "full_attention" => Ok(Self::Attention),
            "mlp" => Ok(Self::Mlp),
            other => Err(format!("unknown Dory2 layer type '{other}'")),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dory2Region {
    Input,
    Recurrent,
    Output,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Dory2KvMode {
    #[default]
    PerLoop,
    LastLoop,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Dory2Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub gdp_value_heads: usize,
    pub gdp_value_dim: usize,
    pub gdp_key_heads: usize,
    pub gdp_key_dim: usize,
    pub gdp_writes: usize,
    pub conv_kernel: usize,
    pub n_input_layers: usize,
    pub n_recurrent_layers: usize,
    pub n_output_layers: usize,
    pub adapter_rank: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub layer_kinds: Vec<Dory2LayerKind>,
    pub max_loops: usize,
    pub default_loops: usize,
    pub eos_token_ids: Vec<u32>,
}

fn parse_u32_or_list(v: &JsonValue, out: &mut Vec<u32>) -> Result<(), String> {
    if let Some(u) = v.as_u64() {
        let id = u32::try_from(u).map_err(|_| format!("eos_token_id {u} overflows u32"))?;
        if !out.contains(&id) {
            out.push(id);
        }
        return Ok(());
    }
    if let Some(arr) = v.as_arr() {
        for item in arr {
            let u = item
                .as_u64()
                .ok_or_else(|| "eos_token_id array must contain integers".to_string())?;
            let id = u32::try_from(u).map_err(|_| format!("eos_token_id {u} overflows u32"))?;
            if !out.contains(&id) {
                out.push(id);
            }
        }
        return Ok(());
    }
    Err("eos_token_id must be an integer or array of integers".into())
}

impl Dory2Config {
    pub fn from_hf_json(root: &JsonValue, gen_cfg: Option<&JsonValue>) -> Result<Self, String> {
        let model_type = root
            .get("model_type")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| "dory2 config missing 'model_type'".to_string())?;
        if model_type != "dory2" {
            return Err(format!(
                "expected model_type 'dory2', got '{model_type}'"
            ));
        }
        if root.get("tie_word_embeddings").and_then(JsonValue::as_bool) == Some(true) {
            return Err("unsupported dory2 setting: tie_word_embeddings=true".into());
        }
        if let Some(act) = root.get("hidden_act").and_then(JsonValue::as_str)
            && act != "relu2"
        {
            return Err(format!(
                "unsupported dory2 hidden_act '{act}' (expected 'relu2')"
            ));
        }
        if root.get("loop_input_mixing").and_then(JsonValue::as_bool) == Some(false) {
            return Err("unsupported dory2 setting: loop_input_mixing=false".into());
        }

        let req_u = |k: &str| -> Result<usize, String> {
            root.get(k)
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("dory2 config missing '{k}'"))
        };

        let vocab_size = req_u("vocab_size")?;
        let hidden_size = req_u("hidden_size")?;
        let intermediate_size = req_u("intermediate_size")?;
        let num_attention_heads = req_u("num_attention_heads")?;
        let num_key_value_heads = req_u("num_key_value_heads")?;
        let head_dim = req_u("head_dim")?;
        let gdp_value_heads = req_u("linear_num_value_heads")?;
        let gdp_value_dim = req_u("linear_value_head_dim")?;
        let gdp_key_heads = req_u("linear_num_key_heads")?;
        let gdp_key_dim = req_u("linear_key_head_dim")?;
        let gdp_writes = root
            .get("linear_num_householder")
            .and_then(JsonValue::as_usize)
            .unwrap_or(3);
        let conv_kernel = root
            .get("linear_conv_kernel_dim")
            .and_then(JsonValue::as_usize)
            .unwrap_or(4);
        let n_input_layers = req_u("n_input_layers")?;
        let n_recurrent_layers = req_u("n_recurrent_layers")?;
        let n_output_layers = req_u("n_output_layers")?;
        let adapter_rank = req_u("loop_adapter_rank")?;
        let rms_norm_eps = root
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| "dory2 config missing 'rms_norm_eps'".to_string())?
            as f32;
        let max_position_embeddings = req_u("max_position_embeddings")?;
        let max_loops = root
            .get("loop_conditioning_max_loops")
            .and_then(JsonValue::as_usize)
            .or_else(|| root.get("n_recurrent_loops").and_then(JsonValue::as_usize))
            .unwrap_or(4);
        let default_loops = 2usize.min(max_loops);

        let num_hidden_layers = req_u("num_hidden_layers")?;
        let layer_types_arr = root
            .get("layer_types")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| "dory2 config missing 'layer_types'".to_string())?;
        if layer_types_arr.len() != num_hidden_layers {
            return Err(format!(
                "dory2 layer_types len {} != num_hidden_layers {num_hidden_layers}",
                layer_types_arr.len()
            ));
        }
        let mut layer_kinds = Vec::with_capacity(layer_types_arr.len());
        for (i, item) in layer_types_arr.iter().enumerate() {
            let s = item
                .as_str()
                .ok_or_else(|| format!("dory2 layer_types[{i}] must be a string"))?;
            let kind = match s {
                "linear_attention" => Dory2LayerKind::Gdp,
                "full_attention" => Dory2LayerKind::Attention,
                "mlp" => Dory2LayerKind::Mlp,
                other => {
                    return Err(format!(
                        "unknown dory2 layer_types[{i}]='{other}'"
                    ));
                }
            };
            layer_kinds.push(kind);
        }

        let mut eos_token_ids = Vec::new();
        if let Some(gc) = gen_cfg
            && let Some(v) = gc.get("eos_token_id")
            && !matches!(v, JsonValue::Null)
        {
            parse_u32_or_list(v, &mut eos_token_ids)?;
        }
        if eos_token_ids.is_empty()
            && let Some(v) = root.get("eos_token_id")
            && !matches!(v, JsonValue::Null)
        {
            parse_u32_or_list(v, &mut eos_token_ids)?;
        }

        let cfg = Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            gdp_value_heads,
            gdp_value_dim,
            gdp_key_heads,
            gdp_key_dim,
            gdp_writes,
            conv_kernel,
            n_input_layers,
            n_recurrent_layers,
            n_output_layers,
            adapter_rank,
            rms_norm_eps,
            max_position_embeddings,
            layer_kinds,
            max_loops,
            default_loops,
            eos_token_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn to_json_bytes(&self) -> Vec<u8> {
        let kinds: Vec<String> = self
            .layer_kinds
            .iter()
            .map(|k| format!("\"{}\"", k.as_str()))
            .collect();
        let eos: Vec<String> = self.eos_token_ids.iter().map(|x| x.to_string()).collect();
        format!(
            concat!(
                "{{\"vocab_size\":{},\"hidden_size\":{},\"intermediate_size\":{},",
                "\"num_attention_heads\":{},\"num_key_value_heads\":{},\"head_dim\":{},",
                "\"gdp_value_heads\":{},\"gdp_value_dim\":{},\"gdp_key_heads\":{},\"gdp_key_dim\":{},",
                "\"gdp_writes\":{},\"conv_kernel\":{},",
                "\"n_input_layers\":{},\"n_recurrent_layers\":{},\"n_output_layers\":{},",
                "\"adapter_rank\":{},\"rms_norm_eps\":{},\"max_position_embeddings\":{},",
                "\"layer_kinds\":[{}],\"max_loops\":{},\"default_loops\":{},\"eos_token_ids\":[{}]}}"
            ),
            self.vocab_size,
            self.hidden_size,
            self.intermediate_size,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.gdp_value_heads,
            self.gdp_value_dim,
            self.gdp_key_heads,
            self.gdp_key_dim,
            self.gdp_writes,
            self.conv_kernel,
            self.n_input_layers,
            self.n_recurrent_layers,
            self.n_output_layers,
            self.adapter_rank,
            self.rms_norm_eps,
            self.max_position_embeddings,
            kinds.join(","),
            self.max_loops,
            self.default_loops,
            eos.join(","),
        )
        .into_bytes()
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        let root = parse_json(bytes)?;
        let req_u = |k: &str| -> Result<usize, String> {
            root.get(k)
                .and_then(JsonValue::as_usize)
                .ok_or_else(|| format!("dory2 config json missing '{k}'"))
        };
        let layer_kinds_arr = root
            .get("layer_kinds")
            .and_then(JsonValue::as_arr)
            .ok_or_else(|| "dory2 config json missing 'layer_kinds'".to_string())?;
        let mut layer_kinds = Vec::with_capacity(layer_kinds_arr.len());
        for (i, item) in layer_kinds_arr.iter().enumerate() {
            let s = item
                .as_str()
                .ok_or_else(|| format!("dory2 layer_kinds[{i}] must be a string"))?;
            layer_kinds.push(Dory2LayerKind::from_json_str(s)?);
        }
        let mut eos_token_ids = Vec::new();
        if let Some(v) = root.get("eos_token_ids")
            && !matches!(v, JsonValue::Null)
        {
            parse_u32_or_list(v, &mut eos_token_ids)?;
        }
        let rms_norm_eps = root
            .get("rms_norm_eps")
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| "dory2 config json missing 'rms_norm_eps'".to_string())?
            as f32;
        let max_loops = req_u("max_loops")?;
        let default_loops = root
            .get("default_loops")
            .and_then(JsonValue::as_usize)
            .unwrap_or_else(|| 2usize.min(max_loops));

        let cfg = Self {
            vocab_size: req_u("vocab_size")?,
            hidden_size: req_u("hidden_size")?,
            intermediate_size: req_u("intermediate_size")?,
            num_attention_heads: req_u("num_attention_heads")?,
            num_key_value_heads: req_u("num_key_value_heads")?,
            head_dim: req_u("head_dim")?,
            gdp_value_heads: req_u("gdp_value_heads")?,
            gdp_value_dim: req_u("gdp_value_dim")?,
            gdp_key_heads: req_u("gdp_key_heads")?,
            gdp_key_dim: req_u("gdp_key_dim")?,
            gdp_writes: req_u("gdp_writes")?,
            conv_kernel: req_u("conv_kernel")?,
            n_input_layers: req_u("n_input_layers")?,
            n_recurrent_layers: req_u("n_recurrent_layers")?,
            n_output_layers: req_u("n_output_layers")?,
            adapter_rank: req_u("adapter_rank")?,
            rms_norm_eps,
            max_position_embeddings: req_u("max_position_embeddings")?,
            layer_kinds,
            max_loops,
            default_loops,
            eos_token_ids,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.vocab_size == 0 {
            return Err("dory2 vocab_size must be > 0".into());
        }
        if self.hidden_size == 0 {
            return Err("dory2 hidden_size must be > 0".into());
        }
        if self.intermediate_size == 0 {
            return Err("dory2 intermediate_size must be > 0".into());
        }
        if self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || !self.num_attention_heads.is_multiple_of(self.num_key_value_heads)
        {
            return Err(format!(
                "invalid dory2 attention heads {}/{}",
                self.num_attention_heads, self.num_key_value_heads
            ));
        }
        if self.head_dim == 0 {
            return Err("dory2 head_dim must be > 0".into());
        }
        if self.gdp_value_heads == 0
            || self.gdp_value_dim == 0
            || self.gdp_key_heads == 0
            || self.gdp_key_dim == 0
            || !self.gdp_value_heads.is_multiple_of(self.gdp_key_heads)
        {
            return Err(format!(
                "invalid dory2 GDP heads v={}x{} k={}x{}",
                self.gdp_value_heads, self.gdp_value_dim, self.gdp_key_heads, self.gdp_key_dim
            ));
        }
        if self.gdp_writes == 0 {
            return Err("dory2 gdp_writes must be > 0".into());
        }
        if self.conv_kernel == 0 {
            return Err("dory2 conv_kernel must be > 0".into());
        }
        let sum_layers = self
            .n_input_layers
            .checked_add(self.n_recurrent_layers)
            .and_then(|v| v.checked_add(self.n_output_layers))
            .ok_or_else(|| "dory2 layer count overflow".to_string())?;
        if sum_layers == 0 || sum_layers != self.layer_kinds.len() {
            return Err(format!(
                "dory2 n_input({}) + n_recurrent({}) + n_output({}) = {} != layer_kinds.len() ({})",
                self.n_input_layers,
                self.n_recurrent_layers,
                self.n_output_layers,
                sum_layers,
                self.layer_kinds.len()
            ));
        }
        if (self.n_recurrent_layers > 0 || self.n_output_layers > 0) && self.adapter_rank == 0 {
            return Err("dory2 adapter_rank must be > 0 when recurrent or output layers exist".into());
        }
        if !self.rms_norm_eps.is_finite() || self.rms_norm_eps <= 0.0 {
            return Err(format!("invalid dory2 rms_norm_eps {}", self.rms_norm_eps));
        }
        if self.max_position_embeddings == 0 {
            return Err("dory2 max_position_embeddings must be > 0".into());
        }
        if self.max_loops == 0 {
            return Err("dory2 max_loops must be > 0".into());
        }
        if self.default_loops == 0 || self.default_loops > self.max_loops {
            return Err(format!(
                "invalid dory2 default_loops {} for max_loops {}",
                self.default_loops, self.max_loops
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.layer_kinds.len()
    }

    #[inline]
    pub fn region(&self, layer: usize) -> Dory2Region {
        assert!(
            layer < self.num_layers(),
            "dory2 layer {layer} out of range {}",
            self.num_layers()
        );
        if layer < self.n_input_layers {
            Dory2Region::Input
        } else if layer < self.n_input_layers + self.n_recurrent_layers {
            Dory2Region::Recurrent
        } else {
            Dory2Region::Output
        }
    }

    #[inline]
    pub fn cond_rows(&self) -> usize {
        self.max_loops * (self.max_loops + 1) / 2
    }

    #[inline]
    pub fn cond_index(&self, loops: usize, k: usize) -> usize {
        assert!(
            loops >= 1 && loops <= self.max_loops,
            "dory2 loops {loops} out of 1..={}",
            self.max_loops
        );
        assert!(k < loops, "dory2 loop index {k} >= loops {loops}");
        loops * (loops - 1) / 2 + k
    }

    #[inline]
    pub fn virtual_layers(&self, loops: usize) -> usize {
        assert!(
            loops >= 1 && loops <= self.max_loops,
            "dory2 loops {loops} out of 1..={}",
            self.max_loops
        );
        self.n_input_layers + loops * self.n_recurrent_layers + self.n_output_layers
    }

    #[inline]
    pub fn virtual_index(&self, layer: usize, k: usize, loops: usize) -> usize {
        assert!(
            loops >= 1 && loops <= self.max_loops,
            "dory2 loops {loops} out of 1..={}",
            self.max_loops
        );
        match self.region(layer) {
            Dory2Region::Input => {
                assert_eq!(k, 0, "dory2 input layer {layer} requires k == 0, got {k}");
                layer
            }
            Dory2Region::Recurrent => {
                assert!(k < loops, "dory2 recurrent layer {layer} k={k} >= loops={loops}");
                self.n_input_layers + k * self.n_recurrent_layers + (layer - self.n_input_layers)
            }
            Dory2Region::Output => {
                assert_eq!(k, 0, "dory2 output layer {layer} requires k == 0, got {k}");
                self.n_input_layers
                    + loops * self.n_recurrent_layers
                    + (layer - self.n_input_layers - self.n_recurrent_layers)
            }
        }
    }

    #[inline]
    pub fn gdp_value_total(&self) -> usize {
        self.gdp_value_heads * self.gdp_value_dim
    }

    #[inline]
    pub fn gdp_key_total(&self) -> usize {
        self.gdp_key_heads * self.gdp_key_dim
    }

    #[inline]
    pub fn gdp_state_len(&self) -> usize {
        self.gdp_value_heads * self.gdp_value_dim * self.gdp_key_dim
    }

    #[inline]
    pub fn conv_channels(&self) -> usize {
        let value_total = self.gdp_value_total();
        let key_total = self.gdp_key_total();
        self.gdp_writes * (value_total + key_total) + key_total
    }

    #[inline]
    pub fn conv_state_len(&self) -> usize {
        (self.conv_kernel - 1) * self.conv_channels()
    }

    #[inline]
    pub fn gdp_in_rows(&self) -> usize {
        self.conv_channels()
            + self.gdp_value_total()
            + self.gdp_writes * self.gdp_value_heads
            + self.gdp_value_heads
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_config() -> Dory2Config {
        let mut layer_kinds = Vec::with_capacity(52);
        for i in 0..52 {
            let kind = if matches!(i, 5 | 12 | 19 | 26 | 33 | 42) {
                Dory2LayerKind::Attention
            } else if i % 2 == 0 {
                Dory2LayerKind::Gdp
            } else {
                Dory2LayerKind::Mlp
            };
            layer_kinds.push(kind);
        }
        Dory2Config {
            vocab_size: 131072,
            hidden_size: 3072,
            intermediate_size: 12288,
            num_attention_heads: 24,
            num_key_value_heads: 8,
            head_dim: 128,
            gdp_value_heads: 96,
            gdp_value_dim: 32,
            gdp_key_heads: 8,
            gdp_key_dim: 64,
            gdp_writes: 3,
            conv_kernel: 4,
            n_input_layers: 14,
            n_recurrent_layers: 24,
            n_output_layers: 14,
            adapter_rank: 256,
            rms_norm_eps: 1e-5,
            max_position_embeddings: 262144,
            layer_kinds,
            max_loops: 4,
            default_loops: 2,
            eos_token_ids: vec![2, 11],
        }
    }

    #[test]
    fn helpers_match_contract_4b() {
        let cfg = sample_config();
        cfg.validate().unwrap();
        assert_eq!(cfg.num_layers(), 52);
        assert_eq!(cfg.region(0), Dory2Region::Input);
        assert_eq!(cfg.region(13), Dory2Region::Input);
        assert_eq!(cfg.region(14), Dory2Region::Recurrent);
        assert_eq!(cfg.region(37), Dory2Region::Recurrent);
        assert_eq!(cfg.region(38), Dory2Region::Output);
        assert_eq!(cfg.region(51), Dory2Region::Output);

        assert_eq!(cfg.cond_rows(), 10);
        let mut idx = 0;
        for loops in 1..=4 {
            for k in 0..loops {
                assert_eq!(cfg.cond_index(loops, k), idx);
                idx += 1;
            }
        }
        assert_eq!(idx, 10);

        for loops in 1..=4 {
            let vlen = cfg.virtual_layers(loops);
            assert_eq!(vlen, 14 + loops * 24 + 14);
            let mut expected = 0usize;
            for l in 0..14 {
                assert_eq!(cfg.virtual_index(l, 0, loops), expected);
                expected += 1;
            }
            for k in 0..loops {
                for l in 14..38 {
                    assert_eq!(cfg.virtual_index(l, k, loops), expected);
                    expected += 1;
                }
            }
            for l in 38..52 {
                assert_eq!(cfg.virtual_index(l, 0, loops), expected);
                expected += 1;
            }
            assert_eq!(expected, vlen);
        }

        assert_eq!(cfg.gdp_value_total(), 3072);
        assert_eq!(cfg.gdp_key_total(), 512);
        assert_eq!(cfg.gdp_state_len(), 96 * 32 * 64);
        assert_eq!(cfg.conv_channels(), 3 * (3072 + 512) + 512);
        assert_eq!(cfg.conv_channels(), 11264);
        assert_eq!(cfg.conv_state_len(), 3 * 11264);
        assert_eq!(cfg.gdp_in_rows(), 11264 + 3072 + 3 * 96 + 96);
    }

    #[test]
    fn json_roundtrip_preserves_fields() {
        let cfg = sample_config();
        let bytes = cfg.to_json_bytes();
        let parsed = Dory2Config::from_json_bytes(&bytes).unwrap();
        assert_eq!(parsed, cfg);
    }

    #[test]
    fn from_hf_json_parses_real_schema_and_eos_fallback() {
        let hf_cfg = br#"{
            "model_type": "dory2",
            "vocab_size": 131072,
            "hidden_size": 3072,
            "tie_word_embeddings": false,
            "rms_norm_eps": 1e-05,
            "max_position_embeddings": 262144,
            "eos_token_id": 11,
            "num_hidden_layers": 4,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "intermediate_size": 12288,
            "hidden_act": "relu2",
            "linear_num_value_heads": 96,
            "linear_value_head_dim": 32,
            "linear_num_key_heads": 8,
            "linear_key_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "linear_num_householder": 3,
            "n_input_layers": 1,
            "n_recurrent_layers": 2,
            "n_output_layers": 1,
            "n_recurrent_loops": 4,
            "loop_conditioning_max_loops": 4,
            "loop_adapter_rank": 256,
            "loop_input_mixing": true,
            "layer_types": ["linear_attention", "mlp", "full_attention", "mlp"]
        }"#;
        let gen_cfg = br#"{"eos_token_id": [2, 11]}"#;
        let root = parse_json(hf_cfg).unwrap();
        let gen_val = parse_json(gen_cfg).unwrap();

        let with_gen = Dory2Config::from_hf_json(&root, Some(&gen_val)).unwrap();
        assert_eq!(with_gen.default_loops, 2);
        assert_eq!(with_gen.max_loops, 4);
        assert_eq!(with_gen.eos_token_ids, vec![2, 11]);
        assert_eq!(
            with_gen.layer_kinds,
            vec![
                Dory2LayerKind::Gdp,
                Dory2LayerKind::Mlp,
                Dory2LayerKind::Attention,
                Dory2LayerKind::Mlp
            ]
        );

        let without_gen = Dory2Config::from_hf_json(&root, None).unwrap();
        assert_eq!(without_gen.eos_token_ids, vec![11]);
    }

    #[test]
    fn from_hf_json_rejects_unknown_layer_type_and_bad_config() {
        let bad = br#"{
            "model_type": "dory2",
            "vocab_size": 64,
            "hidden_size": 64,
            "rms_norm_eps": 1e-5,
            "max_position_embeddings": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "intermediate_size": 128,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 32,
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 32,
            "n_input_layers": 1,
            "n_recurrent_layers": 0,
            "n_output_layers": 0,
            "loop_adapter_rank": 16,
            "layer_types": ["mystery_mixer"]
        }"#;
        let root = parse_json(bad).unwrap();
        let err = Dory2Config::from_hf_json(&root, None).unwrap_err();
        assert!(err.contains("mystery_mixer"), "unexpected err: {err}");
    }

    #[test]
    fn validate_rejects_invalid_fields() {
        let mut cfg = sample_config();
        cfg.default_loops = 5;
        assert!(cfg.validate().is_err());
        cfg.default_loops = 0;
        assert!(cfg.validate().is_err());
        cfg.default_loops = 2;
        cfg.gdp_value_heads = 7;
        assert!(cfg.validate().is_err());
    }
}
