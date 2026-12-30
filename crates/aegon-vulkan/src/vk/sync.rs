use super::*;

#[cfg(debug_assertions)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SyncStage {
    Compute,
    Transfer,
}

#[cfg(debug_assertions)]
const SYNC_DST_COMPUTE: u8 = 1 << 0;
#[cfg(debug_assertions)]
const SYNC_DST_TRANSFER: u8 = 1 << 1;
#[cfg(debug_assertions)]
const SYNC_DST_ALL: u8 = SYNC_DST_COMPUTE | SYNC_DST_TRANSFER;

#[cfg(debug_assertions)]
#[derive(Clone, Copy, Debug)]
pub(super) struct SyncRange {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) stage: SyncStage,
    unsynced_dst: u8,
    pub(super) op: &'static str,
    part: Option<(u32, u32)>,
}

#[cfg(debug_assertions)]
#[derive(Default)]
pub(super) struct SyncRangeTracker {
    recording: bool,
    in_flight: bool,
    dispatches_checked: u64,
    transfers_checked: u64,
    reads: FastMap<VkBuffer, Vec<SyncRange>>,
    pub(super) writes: FastMap<VkBuffer, Vec<SyncRange>>,
}

#[cfg(debug_assertions)]
impl SyncRangeTracker {
    pub(super) fn on_begin(&mut self) {
        assert!(
            !self.in_flight,
            "SyncRangeTracker: begin_batch() called while previous submit_async() has not finished wait_fence()"
        );
        self.recording = true;
        self.reads.clear();
        self.writes.clear();
    }

    pub(super) fn on_submit(&mut self) {
        assert!(
            self.recording,
            "SyncRangeTracker: submit_async() called without active begin_batch()"
        );
        self.recording = false;
        self.in_flight = true;
        self.reads.clear();
        self.writes.clear();
    }

    pub(super) fn on_split_submit(&mut self) {
        assert!(
            self.recording,
            "SyncRangeTracker: split_submit() called without active begin_batch()"
        );
        self.reads.clear();
        self.writes.clear();
    }

    pub(super) fn on_wait_fence(&mut self) {
        self.in_flight = false;
    }

    pub(super) fn on_abort_recording(&mut self) {
        self.recording = false;
        self.in_flight = false;
        self.reads.clear();
        self.writes.clear();
    }

    pub(super) fn on_free_buffer(&mut self, buf: VkBuffer) {
        assert!(
            !self.in_flight,
            "SyncRangeTracker: free_buffer(0x{buf:x}) called while a GPU batch is still in flight"
        );
        self.reads.remove(&buf);
        self.writes.remove(&buf);
    }

    pub(super) fn on_barrier_compute(&mut self) {
        for v in self.reads.values_mut() {
            for r in v.iter_mut() {
                if r.stage == SyncStage::Compute {
                    r.unsynced_dst &= !SYNC_DST_COMPUTE;
                }
            }
            v.retain(|r| r.unsynced_dst != 0);
        }
        for v in self.writes.values_mut() {
            for w in v.iter_mut() {
                if w.stage == SyncStage::Compute {
                    w.unsynced_dst &= !SYNC_DST_COMPUTE;
                }
            }
            v.retain(|w| w.unsynced_dst != 0);
        }
    }

    pub(super) fn on_barrier_transfer(&mut self) {
        self.reads.clear();
        self.writes.clear();
    }

    #[inline]
    fn push_range(map: &mut FastMap<VkBuffer, Vec<SyncRange>>, buf: VkBuffer, range: SyncRange) {
        let v = map.entry(buf).or_default();
        if let Some(prev) = v.iter_mut().find(|r| {
            r.start == range.start
                && r.end == range.end
                && r.stage == range.stage
                && r.part == range.part
        }) {
            prev.unsynced_dst |= range.unsynced_dst;
            prev.op = range.op;
            return;
        }
        v.push(range);
    }

    #[inline]
    fn ranges_overlap(a: &SyncRange, b: &SyncRange) -> bool {
        if a.start >= b.end || b.start >= a.end {
            return false;
        }
        if let (Some((a0, a1)), Some((b0, b1))) = (a.part, b.part)
            && (a1 <= b0 || b1 <= a0)
        {
            return false;
        }
        true
    }

    pub(super) fn record_op(
        &mut self,
        op: &'static str,
        stage: SyncStage,
        reads: &[(VkBuffer, u64, u64, u64, Option<(u32, u32)>)],
        writes: &[(VkBuffer, u64, u64, u64, Option<(u32, u32)>)],
    ) {
        assert!(
            self.recording,
            "SyncRangeTracker: {op} recorded outside begin_batch()..submit_async()"
        );
        let dst_bit = match stage {
            SyncStage::Compute => {
                self.dispatches_checked += 1;
                SYNC_DST_COMPUTE
            }
            SyncStage::Transfer => {
                self.transfers_checked += 1;
                SYNC_DST_TRANSFER
            }
        };
        for &(buf, buf_sz, start, len, part) in reads {
            if len == 0 {
                continue;
            }
            let end = start.checked_add(len).expect("SyncRangeTracker: read range overflow");
            assert!(
                end <= buf_sz,
                "SyncRangeTracker OOB READ in {op}: buf=0x{buf:x} range=[{start}..{end}) > buf_size={buf_sz}"
            );
            let cur = SyncRange { start, end, stage, unsynced_dst: SYNC_DST_ALL, op, part };
            if let Some(prev_ws) = self.writes.get(&buf) {
                for pw in prev_ws {
                    assert!(
                        (pw.unsynced_dst & dst_bit) == 0 || !Self::ranges_overlap(&cur, pw),
                        "SyncRangeTracker REAL RAW HAZARD: {op} ({stage:?}) reads buf=0x{buf:x} [{start}..{end}) after unsynced write by {} ({:?}) [{:?}..{:?})",
                        pw.op, pw.stage, pw.start, pw.end
                    );
                }
            }
        }
        for &(buf, buf_sz, start, len, part) in writes {
            if len == 0 {
                continue;
            }
            let end = start.checked_add(len).expect("SyncRangeTracker: write range overflow");
            assert!(
                end <= buf_sz,
                "SyncRangeTracker OOB WRITE in {op}: buf=0x{buf:x} range=[{start}..{end}) > buf_size={buf_sz}"
            );
            let cur = SyncRange { start, end, stage, unsynced_dst: SYNC_DST_ALL, op, part };
            if let Some(prev_rs) = self.reads.get(&buf) {
                for pr in prev_rs {
                    assert!(
                        (pr.unsynced_dst & dst_bit) == 0 || !Self::ranges_overlap(&cur, pr),
                        "SyncRangeTracker REAL WAR HAZARD: {op} ({stage:?}) writes buf=0x{buf:x} [{start}..{end}) after unsynced read by {} ({:?}) [{:?}..{:?})",
                        pr.op, pr.stage, pr.start, pr.end
                    );
                }
            }
            if let Some(prev_ws) = self.writes.get(&buf) {
                for pw in prev_ws {
                    assert!(
                        (pw.unsynced_dst & dst_bit) == 0 || !Self::ranges_overlap(&cur, pw),
                        "SyncRangeTracker REAL WAW HAZARD: {op} ({stage:?}) writes buf=0x{buf:x} [{start}..{end}) after unsynced write by {} ({:?}) [{:?}..{:?})",
                        pw.op, pw.stage, pw.start, pw.end
                    );
                }
            }
        }
        for &(buf, _, start, len, part) in reads {
            if len > 0 {
                Self::push_range(
                    &mut self.reads,
                    buf,
                    SyncRange {
                        start,
                        end: start + len,
                        stage,
                        unsynced_dst: SYNC_DST_ALL,
                        op,
                        part,
                    },
                );
            }
        }
        for &(buf, _, start, len, part) in writes {
            if len > 0 {
                Self::push_range(
                    &mut self.writes,
                    buf,
                    SyncRange {
                        start,
                        end: start + len,
                        stage,
                        unsynced_dst: SYNC_DST_ALL,
                        op,
                        part,
                    },
                );
            }
        }
    }
}

impl VkContext {
    pub fn debug_sync_stats(&self) -> (u64, u64) {
        #[cfg(debug_assertions)]
        {
            let st = self.sync_tracker.lock().unwrap();
            (st.dispatches_checked, st.transfers_checked)
        }
        #[cfg(not(debug_assertions))]
        {
            (0, 0)
        }
    }

    #[cfg(debug_assertions)]
    pub(super) fn debug_track_dispatch<T>(
        &self,
        pipe: &VkPipelineObj,
        bufs: &[&VkBuf],
        push: &T,
        gx: u32,
        gy: u32,
        _gz: u32,
    ) {
        type Rec = (VkBuffer, u64, u64, u64, Option<(u32, u32)>);
        let read_push = |p: &T| -> Option<&[u8]> {
            Some(unsafe {
                std::slice::from_raw_parts((p as *const T).cast::<u8>(), std::mem::size_of::<T>())
            })
        };
        let as_struct = |bytes: &[u8]| -> Option<*const u8> { Some(bytes.as_ptr()) };
        let _ = as_struct;
        let bytes = read_push(push).unwrap();
        let cast_push = |sz: usize| -> bool { bytes.len() == sz };

        let b_rec = |b: &VkBuf, start: u64, len: u64, part: Option<(u32, u32)>| -> Rec {
            (b.buffer, b.size as u64, start, len, part)
        };
        let push_y_rows = |dst: &mut Vec<Rec>,
                           y_buf: &VkBuf,
                           y_f32_off: u32,
                           rows: u32,
                           batch: u32,
                           y_row_stride: u32| {
            if batch == 0 || rows == 0 {
                return;
            }
            if batch == 1 || y_row_stride == rows {
                dst.push(b_rec(
                    y_buf,
                    y_f32_off as u64 * 4,
                    batch as u64 * rows as u64 * 4,
                    None,
                ));
            } else {
                for t in 0..batch as u64 {
                    dst.push(b_rec(
                        y_buf,
                        (y_f32_off as u64 + t * y_row_stride as u64) * 4,
                        rows as u64 * 4,
                        None,
                    ));
                }
            }
        };

        let p = pipe.pipeline;
        let mut r: Vec<Rec> = Vec::new();
        let mut w: Vec<Rec> = Vec::new();
        let op: &'static str;

        let is_opt = |o: &Option<VkPipelineObj>| o.is_some_and(|x| x.pipeline == p);
        let in_arr5 = |a: &[VkPipelineObj; 5]| a.iter().any(|x| x.pipeline == p);
        let in_arr2 = |a: &[VkPipelineObj; 2]| a.iter().any(|x| x.pipeline == p);
        let in_attn_new = self
            .p_attn_q8_new
            .iter()
            .any(|row| row.iter().any(|x| x.pipeline == p));
        let b8_kind = {
            let g = self.dp4a_b8_pipes.lock().unwrap();
            let has = |slice: &[Option<VkPipelineObj>]| slice.iter().any(|o| o.is_some_and(|x| x.pipeline == p));
            if has(&g.q4_gemm) || has(&g.q4_lane_gemm) {
                1u8
            } else if has(&g.q4_glu) || has(&g.q4_lane_glu) {
                2u8
            } else if has(&g.q3_gemm) {
                3u8
            } else if has(&g.q3_glu) {
                4u8
            } else {
                0u8
            }
        };

        if p == self.p_rmsnorm.pipeline && cast_push(std::mem::size_of::<crate::ops::RmsNormPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::RmsNormPush) };
            op = "rmsnorm";
            let n = gx as u64 * pc.group_size as u64 * 4;
            r.push(b_rec(bufs[0], pc.x_off as u64 * 4, n, None));
            if pc.w_off != u32::MAX {
                if pc.w_broadcast != 0 {
                    r.push(b_rec(bufs[1], pc.w_off as u64 * 4, pc.group_size as u64 * 4, None));
                } else {
                    r.push(b_rec(bufs[1], pc.w_off as u64 * 4, n, None));
                }
            }
            w.push(b_rec(bufs[2], pc.y_off as u64 * 4, n, None));
        } else if p == self.p_rmsnorm_fuse.pipeline && cast_push(std::mem::size_of::<crate::ops::RmsNormFusePush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::RmsNormFusePush) };
            op = "rmsnorm_fuse";
            let n = gx as u64 * pc.group_size as u64 * 4;
            r.push(b_rec(bufs[0], pc.x_off as u64 * 4, n, None));
            r.push(b_rec(bufs[0], pc.h_off as u64 * 4, n, None));
            w.push(b_rec(bufs[0], pc.h_off as u64 * 4, n, None));
            if pc.w1_off != u32::MAX {
                r.push(b_rec(bufs[1], pc.w1_off as u64 * 4, pc.group_size as u64 * 4, None));
            }
            if pc.w2_off != u32::MAX {
                r.push(b_rec(bufs[2], pc.w2_off as u64 * 4, pc.group_size as u64 * 4, None));
                w.push(b_rec(bufs[0], pc.y_off as u64 * 4, n, None));
            }
        } else if p == self.p_f32_gemv.pipeline && cast_push(std::mem::size_of::<crate::ops::F32GemvPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::F32GemvPush) };
            op = "f32_gemv";
            r.push(b_rec(bufs[0], pc.w_vec4_off as u64 * 16, pc.rows as u64 * pc.cols as u64 * 4, None));
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, gy as u64 * pc.cols as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, gy as u64 * pc.rows as u64 * 4, None));
        } else if p == self.p_act_mul.pipeline && cast_push(std::mem::size_of::<crate::ops::ActMulPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ActMulPush) };
            op = "act_mul";
            let n = gy as u64 * pc.count as u64 * 4;
            r.push(b_rec(bufs[0], pc.a_off as u64 * 4, n, None));
            if pc.mode <= 2 {
                let bs = if pc.b_stride != 0 { pc.b_stride } else { pc.count } as u64;
                if bs == pc.count as u64 || gy <= 1 {
                    r.push(b_rec(bufs[1], pc.b_off as u64 * 4, n, None));
                } else {
                    for t in 0..gy as u64 {
                        r.push(b_rec(bufs[1], (pc.b_off as u64 + t * bs) * 4, pc.count as u64 * 4, None));
                    }
                }
            }
            w.push(b_rec(bufs[2], pc.d_off as u64 * 4, n, None));
        } else if (p == self.p_quant_act.pipeline || p == self.p_quant_act_verify.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::QuantActPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::QuantActPush) };
            op = if p == self.p_quant_act.pipeline { "quant_act" } else { "quant_act_verify" };
            let g = pc.total_groups as u64;
            r.push(b_rec(bufs[0], pc.x_vec4_off as u64 * 16, g * 32 * 4, None));
            w.push(b_rec(bufs[1], pc.q_word_off as u64 * 4, g * 32, None));
            w.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, g * 8, None));
        } else if p == self.p_fwht.pipeline && cast_push(std::mem::size_of::<crate::ops::FwhtPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::FwhtPush) };
            op = "fwht";
            let n = ((pc.total_blocks as u64) << pc.had_log2) * 4;
            r.push(b_rec(bufs[0], pc.x_f32_off as u64 * 4, n, None));
            w.push(b_rec(bufs[1], pc.y_f32_off as u64 * 4, n, None));
        } else if p == self.p_quant_act_had.pipeline && cast_push(std::mem::size_of::<crate::ops::QuantActHadPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::QuantActHadPush) };
            op = "quant_act_had";
            let elems = (pc.total_blocks as u64) << pc.had_log2;
            let groups = elems >> 5;
            r.push(b_rec(bufs[0], pc.x_f32_off as u64 * 4, elems * 4, None));
            w.push(b_rec(bufs[1], pc.q_word_off as u64 * 4, groups * 32, None));
            w.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, groups * 8, None));
        } else if (is_opt(&self.p_q4_gemm_dp4a)
            || is_opt(&self.p_q4_gemm_dp4a_tiled)
            || is_opt(&self.p_q2g32_trunk_gemm_dp4a)
            || is_opt(&self.p_q2g32_gemm_dp4a_tiled)
            || is_opt(&self.p_q2g64_gemm_dp4a)
            || is_opt(&self.p_q2g64_gemm_dp4a_tiled))
            && cast_push(std::mem::size_of::<crate::ops::Q4GemmDp4aPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q4GemmDp4aPush) };
            op = "gemm_dp4a";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if (is_opt(&self.p_q3g32_gemm_dp4a) || is_opt(&self.p_q3g32_gemm_dp4a_tiled))
            && cast_push(std::mem::size_of::<Q3g32GemmDp4aPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const Q3g32GemmDp4aPush) };
            op = "q3_gemm_dp4a";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if (p == self.p_q4_gemm.pipeline
            || p == self.p_q4_gemm_exact.pipeline
            || is_opt(&self.p_q4_gemm_f16)
            || p == self.p_q2g32_gemm.pipeline
            || p == self.p_q2g64_moe_gemm.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::Q4GemmPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q4GemmPush) };
            op = "gemm_f32";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64 * 4, None));
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if (p == self.p_q3g32_moe_gemm.pipeline || p == self.p_q3g32_gemm_exact.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::Q3g32GemmPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q3g32GemmPush) };
            op = "q3_moe_gemm_f32";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64 * 4, None));
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if (p == self.p_q4_gemv.pipeline
            || p == self.p_q4_gemv_flat.pipeline
            || p == self.p_q2g32_gemv.pipeline
            || p == self.p_q2g64_gemv.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::Q4GemvPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q4GemvPush) };
            op = "gemv";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.cols as u64 * 4, None));
            if pc.add_to_y != 0 {
                r.push(b_rec(bufs[2], pc.add_to_y as u64 * 4, pc.rows as u64 * 4, None));
            }
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, pc.rows as u64 * 4, None));
        } else if p == self.p_q3g32_gemv.pipeline && cast_push(std::mem::size_of::<Q3g32GemvPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const Q3g32GemvPush) };
            op = "q3_gemv";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.cols as u64 * 4, None));
            if pc.add_to_y != 0 {
                r.push(b_rec(bufs[2], pc.add_to_y as u64 * 4, pc.rows as u64 * 4, None));
            }
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, pc.rows as u64 * 4, None));
        } else if (p == self.p_q4_gemv_glu.pipeline
            || p == self.p_q4_gemv_glu_flat.pipeline
            || p == self.p_q2g32_gemv_glu.pipeline
            || p == self.p_q2g64_gemv_glu.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::Q4GemvGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q4GemvGluPush) };
            op = "gemv_glu";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.cols as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, pc.rows as u64 * 4, None));
        } else if p == self.p_q3g32_gemv_glu.pipeline && cast_push(std::mem::size_of::<Q3g32GemvGluPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const Q3g32GemvGluPush) };
            op = "q3_gemv_glu";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.cols as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, pc.rows as u64 * 4, None));
        } else if ((in_arr5(&self.p_q4_verify_gemm) && self.verify_kernel == VerifyKernel::Dp4a) || b8_kind == 1)
            && cast_push(std::mem::size_of::<crate::ops::VerifyDp4aPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::VerifyDp4aPush) };
            op = "q4_verify_dp4a";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            if pc.ple_off != 0 {
                push_y_rows(&mut r, bufs[3], pc.ple_off, pc.rows, pc.batch, pc.ple_stride);
            }
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if ((in_arr5(&self.p_q3g32_verify_gemm) && self.verify_kernel == VerifyKernel::Dp4a) || b8_kind == 3)
            && cast_push(std::mem::size_of::<crate::ops::Q3VerifyDp4aPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q3VerifyDp4aPush) };
            op = "q3_verify_dp4a";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            if pc.ple_off != 0 {
                push_y_rows(&mut r, bufs[3], pc.ple_off, pc.rows, pc.batch, pc.ple_stride);
            }
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if ((in_arr5(&self.p_q4_verify_gemm_glu) && self.verify_kernel == VerifyKernel::Dp4a) || b8_kind == 2)
            && cast_push(std::mem::size_of::<crate::ops::VerifyDp4aGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::VerifyDp4aGluPush) };
            op = "q4_verify_dp4a_glu";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if ((in_arr5(&self.p_q3g32_verify_gemm_glu) && self.verify_kernel == VerifyKernel::Dp4a) || b8_kind == 4)
            && cast_push(std::mem::size_of::<crate::ops::Q3VerifyDp4aGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q3VerifyDp4aGluPush) };
            op = "q3_verify_dp4a_glu";
            r.push(b_rec(bufs[1], pc.q_uvec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64, None));
            r.push(b_rec(bufs[2], pc.meta_vec2_off as u64 * 8, pc.batch as u64 * (pc.cols as u64 / 32) * 8, None));
            push_y_rows(&mut w, bufs[3], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if ((in_arr5(&self.p_q4_verify_gemm) && self.verify_kernel == VerifyKernel::Cur)
            || in_arr5(&self.p_q4_verify_flat8)
            || p == self.p_q2g32_verify_gemm.pipeline
            || p == self.p_q2g64_verify_gemm.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::VerifyGemmPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::VerifyGemmPush) };
            op = "verify_gemm";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64 * 4, None));
            if pc.ple_off != 0 {
                push_y_rows(&mut r, bufs[2], pc.ple_off, pc.rows, pc.batch, pc.ple_stride);
            }
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if ((in_arr5(&self.p_q4_verify_gemm_glu) && self.verify_kernel == VerifyKernel::Cur)
            || p == self.p_q4_gemm_glu_exact.pipeline
            || p == self.p_q2g32_verify_gemm_glu.pipeline
            || p == self.p_q2g64_verify_gemm_glu.pipeline)
            && cast_push(std::mem::size_of::<crate::ops::VerifyGemmGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::VerifyGemmGluPush) };
            op = "verify_gemm_glu";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64 * 4, None));
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if p == self.p_q3g32_gemm_glu_exact.pipeline
            && cast_push(std::mem::size_of::<crate::ops::Q3VerifyGemmGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Q3VerifyGemmGluPush) };
            op = "q3_gemm_glu_exact";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64 * 4, None));
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if p == self.p_qknorm_rope_q8.pipeline && cast_push(std::mem::size_of::<crate::ops::QkNormRopeQ8Push>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::QkNormRopeQ8Push) };
            op = "qknorm_rope_q8";
            let b = gy as u64;
            let q_dim = pc.n_heads as u64 * pc.hd as u64;
            let q_in_mult = if pc.gate_out_off != u32::MAX { 2 } else { 1 };
            r.push(b_rec(bufs[0], pc.q_in_off as u64 * 4, b * q_dim * q_in_mult * 4, None));
            r.push(b_rec(bufs[0], pc.k_in_off as u64 * 4, b * pc.kv_stride as u64 * 4, None));
            r.push(b_rec(bufs[0], pc.v_in_off as u64 * 4, b * pc.kv_stride as u64 * 4, None));
            if pc.mrope_off != u32::MAX {
                r.push(b_rec(bufs[0], pc.mrope_off as u64 * 4, (2 + 3 * b) * 4, None));
            }
            w.push(b_rec(bufs[2], pc.q_out_off as u64 * 4, b * q_dim * 4, None));
            if pc.gate_out_off != u32::MAX {
                w.push(b_rec(bufs[2], pc.gate_out_off as u64 * 4, b * q_dim * 4, None));
            }
            let kv_cap = (pc.norm_v >> 1) as u64;
            let q8_row_b = pc.kv_stride as u64;
            let sc_row_b = (pc.kv_stride as u64 / 64) * 4;
            if kv_cap == 0 {
                let s0 = pc.kv_slot as u64;
                w.push(b_rec(bufs[3], pc.kv_k_q8_off as u64 * 4 + s0 * q8_row_b, b * q8_row_b, None));
                w.push(b_rec(bufs[3], pc.kv_k_sc_off as u64 * 4 + s0 * sc_row_b, b * sc_row_b, None));
                w.push(b_rec(bufs[3], pc.kv_v_q8_off as u64 * 4 + s0 * q8_row_b, b * q8_row_b, None));
                w.push(b_rec(bufs[3], pc.kv_v_sc_off as u64 * 4 + s0 * sc_row_b, b * sc_row_b, None));
            } else {
                w.push(b_rec(bufs[3], 0, bufs[3].size as u64, None));
            }
        } else if in_attn_new && cast_push(std::mem::size_of::<crate::ops::AttnQ8NewPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::AttnQ8NewPush) };
            op = "attn_q8_new";
            let b = gy as u64;
            let q_dim = pc.n_heads as u64 * pc.hd as u64;
            r.push(b_rec(bufs[0], pc.q_off as u64 * 4, b * q_dim * 4, None));
            r.push(b_rec(bufs[1], 0, bufs[1].size as u64, None));
            if pc.gate_off != u32::MAX && pc.scratch_s_stride == 1 {
                r.push(b_rec(bufs[3], pc.gate_off as u64 * 4, b * q_dim * 4, None));
            }
            if pc.scratch_s_stride == 1 {
                w.push(b_rec(bufs[4], pc.out_off as u64 * 4, b * q_dim * 4, None));
            } else {
                let rec_b = (pc.hd as u64 + 4) * 4;
                w.push(b_rec(bufs[5], 0, b * pc.n_heads as u64 * pc.scratch_s_stride as u64 * rec_b, None));
                w.push(b_rec(bufs[4], pc.out_off as u64 * 4, b * q_dim * 4, None));
            }
        } else if p == self.p_attn_q8_combine.pipeline && cast_push(std::mem::size_of::<crate::ops::AttnQ8CombinePush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::AttnQ8CombinePush) };
            op = "attn_q8_combine";
            let b = gy as u64;
            let q_dim = pc.n_heads as u64 * pc.hd as u64;
            let rec_b = (pc.hd as u64 + 4) * 4;
            r.push(b_rec(bufs[0], 0, b * pc.n_heads as u64 * pc.scratch_s_stride as u64 * rec_b, None));
            if pc.gate_off != u32::MAX {
                r.push(b_rec(bufs[1], pc.gate_off as u64 * 4, b * q_dim * 4, None));
            }
            w.push(b_rec(bufs[2], pc.out_off as u64 * 4, b * q_dim * 4, None));
        } else if p == self.p_head_gate.pipeline && cast_push(std::mem::size_of::<crate::ops::HeadGatePush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::HeadGatePush) };
            op = "head_gate";
            let b = gy as u64;
            r.push(b_rec(bufs[0], pc.gate_off as u64 * 4, b * pc.n_heads as u64 * 4, None));
            let out_b = b * pc.n_heads as u64 * pc.hd as u64 * 4;
            r.push(b_rec(bufs[1], pc.out_off as u64 * 4, out_b, None));
            w.push(b_rec(bufs[1], pc.out_off as u64 * 4, out_b, None));
        } else if p == self.p_shortconv.pipeline && cast_push(std::mem::size_of::<crate::ops::ShortConvPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ShortConvPush) };
            op = "shortconv";
            let hl = pc.kernel.saturating_sub(1) as u64;
            let hs = pc.hs as u64;
            let b = pc.batch as u64;
            let hist_b = hl * hs * 4;
            r.push(b_rec(bufs[2], pc.hist_off as u64 * 4, hist_b, None));
            w.push(b_rec(bufs[2], pc.hist_off as u64 * 4, hist_b, None));
            if (pc.flags & 2) != 0 {
                r.push(b_rec(bufs[0], pc.in_off as u64 * 4, b * hs * 4, None));
            } else {
                r.push(b_rec(bufs[0], pc.in_off as u64 * 4, b * 3 * hs * 4, None));
                r.push(b_rec(bufs[1], pc.w_off as u64 * 4, hs * pc.kernel as u64 * 4, None));
                w.push(b_rec(bufs[3], pc.out_off as u64 * 4, b * hs * 4, None));
                if pc.u_save_off != u32::MAX {
                    w.push(b_rec(bufs[3], pc.u_save_off as u64 * 4, b * hs * 4, None));
                }
                if (pc.flags & 1) != 0 {
                    w.push(b_rec(bufs[4], pc.hist_off as u64 * 4, hist_b, None));
                }
            }
        } else if p == self.p_conv_silu.pipeline && cast_push(std::mem::size_of::<crate::ops::ConvSiluPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ConvSiluPush) };
            op = "conv_silu";
            let d = pc.qkv_dim as u64;
            let b = pc.batch as u64;
            r.push(b_rec(bufs[0], pc.in_off as u64 * 4, b * d * 4, None));
            r.push(b_rec(bufs[2], pc.hist_off as u64 * 4, 3 * d * 4, None));
            w.push(b_rec(bufs[2], pc.hist_off as u64 * 4, 3 * d * 4, None));
            w.push(b_rec(bufs[3], pc.out_off as u64 * 4, b * d * 4, None));
        } else if p == self.p_conv_silu_verify.pipeline && cast_push(std::mem::size_of::<crate::ops::ConvSiluVerifyPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ConvSiluVerifyPush) };
            op = "conv_silu_verify";
            let d = pc.qkv_dim as u64;
            let b = pc.batch as u64;
            r.push(b_rec(bufs[0], pc.in_off as u64 * 4, b * d * 4, None));
            r.push(b_rec(bufs[2], pc.hist_off as u64 * 4, 3 * d * 4, None));
            w.push(b_rec(bufs[2], pc.hist_off as u64 * 4, 3 * d * 4, None));
            w.push(b_rec(bufs[3], pc.out_off as u64 * 4, b * d * 4, None));
            if pc.save_snap != 0 {
                w.push(b_rec(bufs[4], pc.hist_off as u64 * 4, 3 * d * 4, None));
            }
        } else if p == self.p_deltanet.pipeline && cast_push(std::mem::size_of::<crate::ops::DeltaNetPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::DeltaNetPush) };
            op = "deltanet";
            let b = pc.batch as u64;
            let s_b = pc.n_vh as u64 * pc.d_k as u64 * pc.d_v as u64 * 4;
            r.push(b_rec(bufs[0], pc.q_off as u64 * 4, b * pc.qkv_stride as u64 * 4, None));
            r.push(b_rec(bufs[0], pc.z_off as u64 * 4, b * pc.z_stride as u64 * 4, None));
            r.push(b_rec(bufs[0], pc.alpha_off as u64 * 4, b * pc.ab_stride as u64 * 4, None));
            r.push(b_rec(bufs[0], pc.beta_off as u64 * 4, b * pc.ab_stride as u64 * 4, None));
            r.push(b_rec(bufs[2], pc.state_s_off as u64 * 4, s_b, None));
            w.push(b_rec(bufs[2], pc.state_s_off as u64 * 4, s_b, None));
            w.push(b_rec(bufs[3], pc.y_off as u64 * 4, b * pc.z_stride as u64 * 4, None));
        } else if p == self.p_deltanet_verify.pipeline && cast_push(std::mem::size_of::<crate::ops::DeltaNetVerifyPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::DeltaNetVerifyPush) };
            op = "deltanet_verify";
            let b = pc.batch as u64;
            let s_b = pc.n_vh as u64 * pc.d_k as u64 * pc.d_v as u64 * 4;
            let skip_y = (pc.flags & 2) != 0;
            r.push(b_rec(bufs[0], pc.q_off as u64 * 4, b * pc.qkv_stride as u64 * 4, None));
            if !skip_y {
                r.push(b_rec(bufs[0], pc.z_off as u64 * 4, b * pc.z_stride as u64 * 4, None));
            }
            r.push(b_rec(bufs[0], pc.alpha_off as u64 * 4, b * pc.ab_stride as u64 * 4, None));
            r.push(b_rec(bufs[0], pc.beta_off as u64 * 4, b * pc.ab_stride as u64 * 4, None));
            r.push(b_rec(bufs[2], pc.state_s_off as u64 * 4, s_b, None));
            w.push(b_rec(bufs[2], pc.state_s_off as u64 * 4, s_b, None));
            if !skip_y {
                w.push(b_rec(bufs[3], pc.y_off as u64 * 4, b * pc.z_stride as u64 * 4, None));
            }
            if (pc.flags & 1) != 0 {
                w.push(b_rec(bufs[4], pc.state_s_off as u64 * 4, s_b, None));
            }
        } else if p == self.p_moe_topk.pipeline && cast_push(std::mem::size_of::<crate::ops::MoeTopkPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::MoeTopkPush) };
            op = "moe_topk";
            let b = gx as u64;
            r.push(b_rec(bufs[0], pc.logits_off as u64 * 4, b * pc.num_experts as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.ids_off as u64 * 4, b * pc.top_k as u64 * 4, None));
            w.push(b_rec(bufs[3], pc.weights_off as u64 * 4, b * pc.top_k as u64 * 4, None));
        } else if p == self.p_moe_group.pipeline && cast_push(std::mem::size_of::<crate::ops::MoeGroupPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::MoeGroupPush) };
            op = "moe_group";
            r.push(b_rec(bufs[0], pc.ids_off as u64 * 4, pc.batch as u64 * pc.top_k as u64 * 4, None));
            w.push(b_rec(bufs[1], pc.counts_off as u64 * 4, pc.num_experts as u64 * 4, None));
            w.push(b_rec(bufs[1], pc.slots_off as u64 * 4, pc.num_experts as u64 * pc.batch as u64 * 4, None));
        } else if p == self.p_moe_reduce.pipeline && cast_push(std::mem::size_of::<crate::ops::MoeReducePush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::MoeReducePush) };
            op = "moe_reduce";
            let b = pc.batch as u64;
            r.push(b_rec(bufs[0], pc.moe_out_off as u64 * 4, b * pc.top_k as u64 * pc.hs as u64 * 4, None));
            if pc.shared_off != u32::MAX {
                r.push(b_rec(bufs[1], pc.shared_off as u64 * 4, b * pc.hs as u64 * 4, None));
            }
            w.push(b_rec(bufs[1], pc.dst_off as u64 * 4, b * pc.hs as u64 * 4, None));
        } else if (in_arr2(&self.p_moe_q4_glu) || in_arr2(&self.p_moe_q3_glu) || in_arr2(&self.p_moe_q2g32_glu))
            && cast_push(std::mem::size_of::<crate::ops::MoeGluPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::MoeGluPush) };
            op = "moe_glu";
            let b = pc.batch as u64;
            let part = Some((pc.e_start, pc.e_end));
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, b * pc.cols as u64 * 4, None));
            r.push(b_rec(bufs[3], pc.route_ids_off as u64 * 4, b * pc.top_k as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, b * pc.top_k as u64 * pc.rows as u64 * 4, part));
        } else if (in_arr2(&self.p_moe_q4_down) || in_arr2(&self.p_moe_q3_down) || in_arr2(&self.p_moe_q2g32_down))
            && cast_push(std::mem::size_of::<crate::ops::MoeDownPush>())
        {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::MoeDownPush) };
            op = "moe_down";
            let b = pc.batch as u64;
            let part = Some((pc.e_start, pc.e_end));
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, b * pc.top_k as u64 * pc.cols as u64 * 4, None));
            r.push(b_rec(bufs[3], pc.route_ids_off as u64 * 4, b * pc.top_k as u64 * 4, None));
            r.push(b_rec(bufs[4], pc.route_w_off as u64 * 4, b * pc.top_k as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_f32_off as u64 * 4, b * pc.top_k as u64 * pc.rows as u64 * 4, part));
        } else if p == self.p_argmax_s1.pipeline && cast_push(std::mem::size_of::<crate::ops::ArgmaxS1Push>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ArgmaxS1Push) };
            op = "argmax_s1";
            push_y_rows(&mut r, bufs[0], pc.in_off, pc.vocab_size, gy, pc.row_stride);
            w.push(b_rec(bufs[1], 0, gy as u64 * pc.num_blocks as u64 * 4, None));
            w.push(b_rec(bufs[2], 0, gy as u64 * pc.num_blocks as u64 * 4, None));
        } else if p == self.p_argmax_s2.pipeline && cast_push(std::mem::size_of::<crate::ops::ArgmaxS2Push>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::ArgmaxS2Push) };
            op = "argmax_s2";
            r.push(b_rec(bufs[0], 0, gy as u64 * pc.num_blocks as u64 * 4, None));
            r.push(b_rec(bufs[1], 0, gy as u64 * pc.num_blocks as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.out_u32_off as u64 * 4, gy as u64 * 4, None));
        } else if p == self.p_qwen4_conv_silu.pipeline && cast_push(std::mem::size_of::<crate::ops::Qwen4ConvSiluPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Qwen4ConvSiluPush) };
            op = "qwen4_conv_silu";
            let d = pc.qkv_dim as u64;
            let b = pc.batch as u64;
            r.push(b_rec(bufs[0], pc.in_off as u64 * 4, b * pc.in_stride as u64 * 4, None));
            r.push(b_rec(bufs[2], pc.hist_off as u64 * 4, 3 * d * 4, None));
            w.push(b_rec(bufs[2], pc.hist_off as u64 * 4, 3 * d * 4, None));
            w.push(b_rec(bufs[3], pc.out_off as u64 * 4, b * d * 4, None));
            if pc.z_dim > 0 {
                w.push(b_rec(bufs[3], pc.z_out_off as u64 * 4, b * pc.z_dim as u64 * 4, None));
            }
        } else if p == self.p_rmsnorm_batch.pipeline && cast_push(std::mem::size_of::<crate::ops::RmsNormBatchPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::RmsNormBatchPush) };
            op = "rmsnorm_batch";
            let b = gy as u64;
            let span = b * pc.tok_stride as u64 * 4;
            r.push(b_rec(bufs[0], pc.x_off as u64 * 4, span, None));
            r.push(b_rec(bufs[1], pc.w_off as u64 * 4, gx as u64 * pc.group_size as u64 * 4, None));
            w.push(b_rec(bufs[2], pc.y_off as u64 * 4, span, None));
        } else if p == self.p_dory2_gdp.pipeline && cast_push(std::mem::size_of::<crate::ops::Dory2GdpPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Dory2GdpPush) };
            op = "dory2_gdp";
            let b = pc.batch as u64;
            let vd = pc.n_vh as u64 * pc.d_v as u64;
            let s_b = vd * pc.d_k as u64 * 4;
            r.push(b_rec(bufs[0], pc.conv_off as u64 * 4, b * pc.conv_stride as u64 * 4, None));
            r.push(b_rec(bufs[1], pc.in_off as u64 * 4, b * pc.in_stride as u64 * 4, None));
            r.push(b_rec(bufs[3], pc.state_s_off as u64 * 4, s_b, None));
            w.push(b_rec(bufs[3], pc.state_s_off as u64 * 4, s_b, None));
            w.push(b_rec(bufs[4], pc.y_off as u64 * 4, b * vd * 4, None));
        } else if p == self.p_dory2_norm_cond.pipeline && cast_push(std::mem::size_of::<crate::ops::Dory2NormCondPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Dory2NormCondPush) };
            op = "dory2_norm_cond";
            if pc.mode == 3 {
                let b = gy as u64;
                let span = b * pc.in1_off as u64 * 4;
                r.push(b_rec(bufs[0], pc.in0_off as u64 * 4, span, None));
                w.push(b_rec(bufs[0], pc.in0_off as u64 * 4, span, None));
            } else {
                let n = gx as u64 * pc.hs as u64 * 4;
                if pc.mode == 0 {
                    r.push(b_rec(bufs[0], pc.in0_off as u64 * 4, n, None));
                    if pc.prev_y_off != u32::MAX {
                        r.push(b_rec(bufs[0], pc.prev_y_off as u64 * 4, n, None));
                        w.push(b_rec(bufs[0], pc.in0_off as u64 * 4, n, None));
                    }
                    w.push(b_rec(bufs[0], pc.out0_off as u64 * 4, n, None));
                } else if pc.mode == 1 && pc.prev_y_off != u32::MAX {
                    r.push(b_rec(bufs[0], pc.out1_off as u64 * 4, n, None));
                    r.push(b_rec(bufs[0], pc.prev_y_off as u64 * 4, n, None));
                    w.push(b_rec(bufs[0], pc.in0_off as u64 * 4, n, None));
                    w.push(b_rec(bufs[0], pc.in1_off as u64 * 4, n, None));
                    w.push(b_rec(bufs[0], pc.out0_off as u64 * 4, n, None));
                    w.push(b_rec(bufs[0], pc.out1_off as u64 * 4, n, None));
                } else {
                    r.push(b_rec(bufs[0], pc.in0_off as u64 * 4, n, None));
                    r.push(b_rec(bufs[0], pc.in1_off as u64 * 4, n, None));
                    w.push(b_rec(bufs[0], pc.out0_off as u64 * 4, n, None));
                    w.push(b_rec(bufs[0], pc.out1_off as u64 * 4, n, None));
                }
            }
        } else if p == self.p_dory2_q4_adapter_up.pipeline && cast_push(std::mem::size_of::<crate::ops::Dory2Q4AdapterUpPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Dory2Q4AdapterUpPush) };
            op = "dory2_q4_adapter_up";
            let b = pc.batch as u64;
            r.push(b_rec(bufs[2], pc.ad_off as u64 * 4, b * pc.cols as u64 * 4, None));
            if pc.mode == 0 {
                push_y_rows(&mut r, bufs[3], pc.x_off, pc.rows, pc.batch, pc.x_row_stride);
            }
            push_y_rows(&mut w, bufs[3], pc.x_off, pc.rows, pc.batch, pc.x_row_stride);
        } else if p == self.p_dory2_elem.pipeline && cast_push(std::mem::size_of::<crate::ops::Dory2ElemPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Dory2ElemPush) };
            op = "dory2_elem";
            let n = gy as u64 * pc.count as u64 * 4;
            match pc.mode {
                0 | 1 => {
                    r.push(b_rec(bufs[0], pc.a_off as u64 * 4, n, None));
                    w.push(b_rec(bufs[0], pc.a_off as u64 * 4, n, None));
                }
                2 | 3 => {
                    r.push(b_rec(bufs[0], pc.a_off as u64 * 4, n, None));
                    r.push(b_rec(bufs[0], pc.b_off as u64 * 4, n, None));
                    w.push(b_rec(bufs[0], pc.a_off as u64 * 4, n, None));
                }
                4 => {
                    r.push(b_rec(bufs[0], pc.a_off as u64 * 4, n, None));
                    r.push(b_rec(bufs[0], pc.b_off as u64 * 4, n, None));
                    r.push(b_rec(bufs[0], pc.c_off as u64 * 4, n, None));
                    w.push(b_rec(bufs[0], pc.a_off as u64 * 4, n, None));
                }
                5 => {
                    r.push(b_rec(bufs[0], pc.a_off as u64 * 4, n, None));
                    w.push(b_rec(bufs[0], pc.b_off as u64 * 4, n, None));
                    if pc.c_off != u32::MAX {
                        w.push(b_rec(bufs[0], pc.c_off as u64 * 4, n, None));
                    }
                }
                _ => {}
            }
        } else if p == self.p_dory2_bf16_gemm.pipeline && cast_push(std::mem::size_of::<crate::ops::Dory2Bf16GemmPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const crate::ops::Dory2Bf16GemmPush) };
            op = "dory2_bf16_gemm";
            r.push(b_rec(bufs[1], pc.x_vec4_off as u64 * 16, pc.batch as u64 * pc.cols as u64 * 4, None));
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else if p == self.p_fitq_fwht.pipeline && cast_push(std::mem::size_of::<FitqFwhtPush>()) {
            let pc = unsafe { &*(bytes.as_ptr() as *const FitqFwhtPush) };
            op = "fitq_fwht";
            let span = pc.batch as u64 * pc.vec_len as u64 * 4;
            if pc.idx_off == u32::MAX {
                r.push(b_rec(bufs[0], pc.x_f32_off as u64 * 4, span, None));
            } else {
                r.push(b_rec(bufs[3], pc.idx_off as u64 * 4, pc.batch as u64 * 4, None));
            }
            if pc.block_size > 1 && (pc.mode == 1 || pc.mode == 2) {
                r.push(b_rec(
                    bufs[2],
                    pc.signs_word_off as u64 * 4,
                    pc.vec_len.div_ceil(32) as u64 * 4,
                    None,
                ));
            }
            w.push(b_rec(bufs[1], pc.y_f32_off as u64 * 4, span, None));
        } else if (p == self.p_fitq_gemm.pipeline || p == self.p_fitq_dense_gemm.pipeline)
            && cast_push(std::mem::size_of::<FitqGemmPush>())
        {
            const FITQ_W_TAB: [u64; 15] = [4, 6, 8, 10, 12, 14, 16, 20, 24, 28, 32, 36, 40, 44, 48];
            let pc = unsafe { &*(bytes.as_ptr() as *const FitqGemmPush) };
            op = "fitq_gemm";
            let streams_bytes = if pc.code_id == 15 {
                pc.rows as u64 * (pc.cols as u64 >> 2) * 4
            } else if (pc.code_id as usize) < FITQ_W_TAB.len() {
                (pc.rows as u64 >> 4) * (pc.cols as u64 >> 4) * FITQ_W_TAB[pc.code_id as usize] * 4
            } else {
                0
            };
            r.push(b_rec(bufs[0], pc.streams_word_off as u64 * 4, streams_bytes, None));
            r.push(b_rec(bufs[0], pc.srow_word_off as u64 * 4, pc.rows as u64 * 4, None));
            push_y_rows(&mut r, bufs[1], pc.x_f32_off, pc.cols, pc.batch, pc.x_row_stride);
            push_y_rows(&mut w, bufs[2], pc.y_f32_off, pc.rows, pc.batch, pc.y_row_stride);
        } else {
            return;
        }

        self.sync_tracker
            .lock()
            .unwrap()
            .record_op(op, SyncStage::Compute, &r, &w);
    }
}
