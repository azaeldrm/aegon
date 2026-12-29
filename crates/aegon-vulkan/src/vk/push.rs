#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3g32GemvPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub alpha: f32,
    pub add_to_y: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3g32GemvGluPush {
    pub rows: u32,
    pub cols: u32,
    pub g_qs_word_off: u32,
    pub g_hi1_word_off: u32,
    pub g_sc_word_off: u32,
    pub u_qs_word_off: u32,
    pub u_hi1_word_off: u32,
    pub u_sc_word_off: u32,
    pub x_vec4_off: u32,
    pub y_f32_off: u32,
    pub mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q3g32GemmDp4aPush {
    pub rows: u32,
    pub cols: u32,
    pub qs_word_off: u32,
    pub hi1_word_off: u32,
    pub sc_word_off: u32,
    pub q_uvec4_off: u32,
    pub meta_vec2_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FitqFwhtPush {
    pub total_blocks: u32,
    pub block_size: u32,
    pub vec_len: u32,
    pub x_f32_off: u32,
    pub y_f32_off: u32,
    pub signs_word_off: u32,
    pub idx_off: u32,
    pub mode: u32,
    pub batch: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FitqGemmPush {
    pub rows: u32,
    pub cols: u32,
    pub streams_word_off: u32,
    pub srow_word_off: u32,
    pub code_id: u32,
    pub unit_bits: u32,
    pub x_f32_off: u32,
    pub y_f32_off: u32,
    pub batch: u32,
    pub y_row_stride: u32,
    pub x_row_stride: u32,
}

const _: () = {
    const fn check_push<T>(expected: usize) {
        let sz = std::mem::size_of::<T>();
        assert!(sz == expected, "Vulkan push-constant struct byte size mismatch with shader");
        assert!(sz <= 128, "Vulkan push-constant struct exceeds guaranteed 128-byte Vulkan 1.1 limit");
        assert!(sz.is_multiple_of(4), "Vulkan push-constant struct size must be a multiple of 4 bytes");
    }
    check_push::<Q3g32GemvPush>(36);
    check_push::<Q3g32GemvGluPush>(44);
    check_push::<Q3g32GemmDp4aPush>(40);
    check_push::<FitqFwhtPush>(36);
    check_push::<FitqGemmPush>(44);
};
