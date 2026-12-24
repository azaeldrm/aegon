//! Temporary output file and progress tracking.

use super::*;

/// Constructs `<output>.tmp` in the same directory so the final rename is atomic.
pub fn tmp_path_for(output: &Path) -> PathBuf {
    let mut os = output.as_os_str().to_os_string();
    os.push(".tmp");
    PathBuf::from(os)
}

pub(super) struct TmpFileGuard {
    pub(super) path: PathBuf,
    armed: bool,
}

impl TmpFileGuard {
    pub(super) fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    pub(super) fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TmpFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

pub(super) struct ProgressTracker<'a> {
    cb: &'a mut dyn FnMut(PackProgress) -> bool,
    pub(super) done: u64,
    pub(super) total: u64,
    last_fraction: f32,
}

impl<'a> ProgressTracker<'a> {
    pub(super) fn new(cb: &'a mut dyn FnMut(PackProgress) -> bool) -> Self {
        Self {
            cb,
            done: 0,
            total: 0,
            last_fraction: 0.0,
        }
    }

    pub(super) fn set_total(&mut self, total: u64) {
        self.total = total;
    }

    pub(super) fn emit(&mut self, stage: impl Into<String>, fraction: f32) -> Result<(), PackError> {
        let clamped = fraction.clamp(self.last_fraction, 1.0);
        self.last_fraction = clamped;
        let cont = (self.cb)(PackProgress {
            stage: stage.into(),
            done: self.done.min(self.total),
            total: self.total,
            fraction: clamped,
        });
        if cont {
            Ok(())
        } else {
            Err(PackError::Cancelled)
        }
    }

    pub(super) fn advance(&mut self, bytes: u64, stage: impl Into<String>) -> Result<(), PackError> {
        self.done = self.done.saturating_add(bytes);
        let frac = if self.total > 0 {
            let ratio = (self.done as f64 / self.total as f64).clamp(0.0, 1.0);
            (0.02 + 0.96 * ratio) as f32
        } else {
            0.02
        };
        let clamped = frac.clamp(self.last_fraction, 0.98);
        self.last_fraction = clamped;
        let cont = (self.cb)(PackProgress {
            stage: stage.into(),
            done: self.done.min(self.total),
            total: self.total,
            fraction: clamped,
        });
        if cont {
            Ok(())
        } else {
            Err(PackError::Cancelled)
        }
    }

    pub(super) fn finish(&mut self) {
        self.done = self.total;
        self.last_fraction = 1.0;
        let _ = (self.cb)(PackProgress {
            stage: "Complete".to_string(),
            done: self.total,
            total: self.total,
            fraction: 1.0,
        });
    }
}
