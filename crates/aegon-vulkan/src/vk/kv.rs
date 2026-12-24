//! K/V handoff kernels: export and import as FP16 or Q8.

use super::*;

impl VkContext {
    /// Whether both GPU KV Vhf export and import compute pipelines are available.
    #[inline]
    pub fn has_kv_vhf_pipelines(&self) -> bool {
        self.p_kv_export_vhf.is_some() && self.p_kv_import_vhf.is_some()
    }

    /// Whether both GPU KV Q8_G32 export and import compute pipelines are available.
    #[inline]
    pub fn has_kv_q8_pipelines(&self) -> bool {
        self.p_kv_export_q8.is_some() && self.p_kv_import_q8.is_some()
    }

    /// Record GPU Q8_G32 -> Hexagon Vhf FP16 export dispatch(es) for one K or V tensor,
    /// chunking `pos_count` if needed to stay within `maxComputeWorkGroupCount[0]`.
    pub fn cmd_kv_export_vhf(
        &self,
        kv_buf: &VkBuf,
        kv_byte_off: u64,
        kv_byte_range: u64,
        out_buf: &VkBuf,
        out_byte_off: u64,
        out_byte_range: u64,
        push: &KvExportVhfPush,
    ) -> Result<(), String> {
        let pipe = self
            .p_kv_export_vhf
            .as_ref()
            .ok_or_else(|| "vk_kv_export_vhf pipeline unavailable".to_string())?;
        if push.pos_count == 0 || push.n_kv == 0 || push.hd == 0 {
            return Ok(());
        }
        let words_per_row = push.hd >> 1;
        let max_wg_x = self.max_compute_workgroup_count[0].min(65535);
        let max_pos_per_dispatch = ((max_wg_x as u64 * 64) / (words_per_row as u64).max(1))
            .min(u32::MAX as u64)
            .max(1) as u32;
        let mut done = 0u32;
        while done < push.pos_count {
            let chunk = (push.pos_count - done).min(max_pos_per_dispatch);
            let mut sub = *push;
            sub.pos_start = push.pos_start + done;
            sub.pos_count = chunk;
            let total_words = (chunk as u64) * (words_per_row as u64);
            let gx = total_words.div_ceil(64) as u32;
            self.dispatch_ranges(
                pipe,
                &[
                    (kv_buf, kv_byte_off, kv_byte_range),
                    (out_buf, out_byte_off, out_byte_range),
                ],
                &sub,
                gx,
                push.n_kv,
                1,
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Record GPU Hexagon Vhf FP16 -> Q8_G32 import dispatch(es) for one K or V tensor,
    /// chunking `pos_count` if needed to stay within `maxComputeWorkGroupCount[0]`.
    pub fn cmd_kv_import_vhf(
        &self,
        in_buf: &VkBuf,
        in_byte_off: u64,
        in_byte_range: u64,
        kv_buf: &VkBuf,
        kv_byte_off: u64,
        kv_byte_range: u64,
        push: &KvImportVhfPush,
    ) -> Result<(), String> {
        let pipe = self
            .p_kv_import_vhf
            .as_ref()
            .ok_or_else(|| "vk_kv_import_vhf pipeline unavailable".to_string())?;
        if push.pos_count == 0 || push.n_kv == 0 || push.hd == 0 {
            return Ok(());
        }
        let n_blk = push.hd >> 6;
        let max_wg_x = self.max_compute_workgroup_count[0].min(65535);
        let max_pos_per_dispatch = ((max_wg_x as u64 * 2) / (n_blk as u64).max(1))
            .min(u32::MAX as u64)
            .max(1) as u32;
        let mut done = 0u32;
        while done < push.pos_count {
            let chunk = (push.pos_count - done).min(max_pos_per_dispatch);
            let mut sub = *push;
            sub.pos_start = push.pos_start + done;
            sub.pos_count = chunk;
            let total_blks = (chunk as u64) * (n_blk as u64);
            let gx = total_blks.div_ceil(2) as u32;
            self.dispatch_ranges(
                pipe,
                &[
                    (in_buf, in_byte_off, in_byte_range),
                    (kv_buf, kv_byte_off, kv_byte_range),
                ],
                &sub,
                gx,
                push.n_kv,
                1,
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Record GPU Q8_G32 slot-major -> Hexagon Q8_G32 head-major export dispatch(es) for one K or V
    /// tensor, chunking `pos_count` if needed to stay within `maxComputeWorkGroupCount[0]`.
    pub fn cmd_kv_export_q8(
        &self,
        kv_buf: &VkBuf,
        kv_byte_off: u64,
        kv_byte_range: u64,
        out_buf: &VkBuf,
        out_byte_off: u64,
        out_byte_range: u64,
        push: &KvExportQ8Push,
    ) -> Result<(), String> {
        let pipe = self
            .p_kv_export_q8
            .as_ref()
            .ok_or_else(|| "vk_kv_export_q8 pipeline unavailable".to_string())?;
        if push.pos_count == 0 || push.n_kv == 0 || push.hd == 0 {
            return Ok(());
        }
        let q8_wpr = push.hd >> 2;
        let max_wg_x = self.max_compute_workgroup_count[0].min(65535);
        let max_pos_per_dispatch = ((max_wg_x as u64 * 64) / (q8_wpr as u64).max(1))
            .min(u32::MAX as u64)
            .max(1) as u32;
        let mut done = 0u32;
        while done < push.pos_count {
            let chunk = (push.pos_count - done).min(max_pos_per_dispatch);
            let mut sub = *push;
            sub.pos_start = push.pos_start + done;
            sub.pos_count = chunk;
            let total_words = (chunk as u64) * (q8_wpr as u64);
            let gx = total_words.div_ceil(64) as u32;
            self.dispatch_ranges(
                pipe,
                &[
                    (kv_buf, kv_byte_off, kv_byte_range),
                    (out_buf, out_byte_off, out_byte_range),
                ],
                &sub,
                gx,
                push.n_kv,
                1,
            )?;
            done += chunk;
        }
        Ok(())
    }

    /// Record GPU Hexagon Q8_G32 head-major -> Q8_G32 slot-major import dispatch(es) for one K or V
    /// tensor, chunking `pos_count` if needed to stay within `maxComputeWorkGroupCount[0]`.
    pub fn cmd_kv_import_q8(
        &self,
        in_buf: &VkBuf,
        in_byte_off: u64,
        in_byte_range: u64,
        kv_buf: &VkBuf,
        kv_byte_off: u64,
        kv_byte_range: u64,
        push: &KvImportQ8Push,
    ) -> Result<(), String> {
        let pipe = self
            .p_kv_import_q8
            .as_ref()
            .ok_or_else(|| "vk_kv_import_q8 pipeline unavailable".to_string())?;
        if push.pos_count == 0 || push.n_kv == 0 || push.hd == 0 {
            return Ok(());
        }
        let q8_wpr = push.hd >> 2;
        let max_wg_x = self.max_compute_workgroup_count[0].min(65535);
        let max_pos_per_dispatch = ((max_wg_x as u64 * 64) / (q8_wpr as u64).max(1))
            .min(u32::MAX as u64)
            .max(1) as u32;
        let mut done = 0u32;
        while done < push.pos_count {
            let chunk = (push.pos_count - done).min(max_pos_per_dispatch);
            let mut sub = *push;
            sub.pos_start = push.pos_start + done;
            sub.pos_count = chunk;
            let total_words = (chunk as u64) * (q8_wpr as u64);
            let gx = total_words.div_ceil(64) as u32;
            self.dispatch_ranges(
                pipe,
                &[
                    (in_buf, in_byte_off, in_byte_range),
                    (kv_buf, kv_byte_off, kv_byte_range),
                ],
                &sub,
                gx,
                push.n_kv,
                1,
            )?;
            done += chunk;
        }
        Ok(())
    }
}
