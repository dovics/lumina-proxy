//! Logging initialization for the proxy
//!
//! This module handles initialization of the tracing subscriber
//! with configurable console and file output, and log rotation.

use crate::config::{FileLoggingConfig, LoggingConfig, RotationStrategy};
use crate::types::ProxyError;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tracing::Level;
use tracing_appender::rolling::{RollingFileAppender, Rotation};
use tracing_subscriber::{
    EnvFilter,
    fmt::{self},
    prelude::*,
};

/// Initialize the logging system based on the provided configuration
///
/// Sets up the tracing subscriber with:
/// - Console output (human-readable) if enabled
/// - File output (JSON) with rotation if enabled
/// - Configurable log level
pub fn init_logging(config: &LoggingConfig) -> Result<(), ProxyError> {
    // Parse log level
    let log_level = match config.level.to_lowercase().as_str() {
        "trace" => Level::TRACE,
        "debug" => Level::DEBUG,
        "info" => Level::INFO,
        "warn" => Level::WARN,
        "error" => Level::ERROR,
        _ => {
            return Err(ProxyError::ConfigError(format!(
                "Invalid log level: {}",
                config.level
            )));
        }
    };

    // Create a filter with the configured level
    let filter = EnvFilter::builder()
        .with_default_directive(log_level.into())
        .from_env_lossy();

    // Start building the subscriber
    let mut layers = Vec::new();

    // Add console layer if enabled (human-readable formatting)
    if config.console {
        let console_layer = fmt::layer()
            .with_target(true)
            .with_ansi(true)
            .with_writer(std::io::stdout);
        layers.push(console_layer.boxed());
    }

    // Add file layer if enabled
    if let Some(file_config) = &config.file
        && file_config.enabled
    {
        // Get the log file path
        let path = file_config.path.as_deref().ok_or_else(|| {
            ProxyError::ConfigError("File logging enabled but no path provided".into())
        })?;

        // Get directory and filename prefix from path
        let (directory, filename_prefix) = split_path(path);

        // Create appender based on rotation strategy
        let max_log_files = file_config.max_files.unwrap_or(5);
        let builder = RollingFileAppender::builder()
            .filename_prefix(filename_prefix)
            .max_log_files(max_log_files as usize);

        // `rotation: "size"` is honoured for real: a SharedRotatingWriter
        // rotates the active file once it reaches max_size_mb. Previously
        // that configuration silently fell back to daily rotation (ROADMAP
        // §4.6) — a config item that lied about what it does.
        let file_writer: Box<dyn Fn() -> Box<dyn Write> + Send + Sync> =
            match file_config.rotation.unwrap_or(RotationStrategy::Never) {
                RotationStrategy::Daily => {
                    let appender =
                        Arc::new(builder.rotation(Rotation::DAILY).build(directory).map_err(
                            |e| {
                                ProxyError::ConfigError(format!(
                                    "Failed to create daily log appender: {}",
                                    e
                                ))
                            },
                        )?);
                    Box::new(move || Box::new(AppenderWriter(appender.clone())) as Box<dyn Write>)
                }
                RotationStrategy::Size => {
                    let writer = SharedRotatingWriter::new(path, file_config, max_log_files)?;
                    Box::new(move || Box::new(writer.clone()) as Box<dyn Write>)
                }
                RotationStrategy::Never => {
                    let appender =
                        Arc::new(builder.rotation(Rotation::NEVER).build(directory).map_err(
                            |e| {
                                ProxyError::ConfigError(format!(
                                    "Failed to create log appender: {}",
                                    e
                                ))
                            },
                        )?);
                    Box::new(move || Box::new(AppenderWriter(appender.clone())) as Box<dyn Write>)
                }
            };

        // Create JSON-formatted file layer. The closure hands out a fresh
        // owned `Box<dyn Write>` per call — the `Fn() -> W` MakeWriter
        // blanket impl of tracing-subscriber takes it from there.
        let file_layer = fmt::layer()
            .json()
            .with_target(true)
            .with_writer(file_writer);
        layers.push(file_layer.boxed());
    }

    // If neither console nor file is enabled, run silently (no output)
    // This allows the proxy to run without any logging output when desired

    // Build and set the global subscriber
    tracing_subscriber::Registry::default()
        .with(filter)
        .with(layers)
        .try_init()
        .map_err(|e| ProxyError::ConfigError(format!("Failed to initialize logging: {}", e)))?;

    Ok(())
}

/// Split a path into directory and filename
///
/// If the path has no directory component, returns "." as the directory
fn split_path(path: &str) -> (&str, &str) {
    match path.rsplit_once('/') {
        Some((dir, file)) => (dir, file),
        None => {
            // No directory separator, use current directory
            (".", path)
        }
    }
}

// ============================================================================
// Size-based rotation writer (ROADMAP §4.6)
// ============================================================================

/// Adapter that lets a (non-Clone) `RollingFileAppender` sit behind an owned
/// `Arc` and be written to from an owned handle: the appender's own
/// `MakeWriter` impl needs a borrow, which cannot escape a per-call closure.
struct AppenderWriter(Arc<RollingFileAppender>);

impl Write for AppenderWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        use tracing_subscriber::fmt::writer::MakeWriter as _;
        self.0.make_writer().write(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        use tracing_subscriber::fmt::writer::MakeWriter as _;
        self.0.make_writer().flush()
    }
}

/// A size-rotating log file writer.
///
/// `rotation: "size"` previously fell back to daily rotation silently — this
/// writer makes the configuration tell the truth. The active log file is
/// always exactly the configured `path`; when it would exceed `max_size_mb`,
/// the older generations are shifted up (`path.1`, `path.2`, ...), the oldest
/// one beyond `max_files` is deleted, and a fresh active file takes its place.
///
/// Every write goes through the shared mutex, so logging stays thread-safe
/// with no extra dependency. Cloning shares the same underlying state, which
/// is how the per-call closure hands the layer an owned handle.
#[derive(Clone)]
struct SharedRotatingWriter {
    inner: Arc<Mutex<RotatingCore>>,
}

impl SharedRotatingWriter {
    /// Open (or continue) the active log file at `path`.
    fn new(
        path: &str,
        file_config: &FileLoggingConfig,
        max_log_files: u32,
    ) -> Result<Self, ProxyError> {
        let active_path = PathBuf::from(path);
        let max_bytes = (file_config.max_size_mb.unwrap_or(10))
            .saturating_mul(1024)
            .saturating_mul(1024);
        if max_bytes == 0 {
            return Err(ProxyError::ConfigError(
                "max_size_mb must be at least 1 when rotation is \"size\"".into(),
            ));
        }

        // Ensure the directory exists (the builder appender does the same).
        if let Some(parent) = active_path.parent()
            && !parent.as_os_str().is_empty()
        {
            let _ = fs::create_dir_all(parent);
        }

        let (file, current_len) = open_append(&active_path).map_err(|e| {
            ProxyError::ConfigError(format!(
                "Failed to open log file {}: {}",
                active_path.display(),
                e
            ))
        })?;

        Ok(Self {
            inner: Arc::new(Mutex::new(RotatingCore {
                file,
                current_len,
                max_bytes,
                max_files: max_log_files.max(1),
                path: active_path,
            })),
        })
    }
}

impl Write for SharedRotatingWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut core = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        if core.current_len + buf.len() as u64 > core.max_bytes {
            core.rotate();
        }
        let n = core.file.write(buf)?;
        core.current_len += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .file
            .flush()
    }
}

/// The shared, lock-guarded state of the size-rotating file writer.
struct RotatingCore {
    /// The active log file — always exactly the configured `path`.
    file: fs::File,
    /// Current length of the active file, tracked incrementally.
    current_len: u64,
    /// Rotate once the active file would exceed this many bytes.
    max_bytes: u64,
    /// How many rotated generations (plus the active file) to keep.
    max_files: u32,
    /// The active file's path; rotated generations get numeric suffixes
    /// appended (`path.1`, `path.2`, ...).
    path: PathBuf,
}

impl RotatingCore {
    /// Shift older generations up by one, delete the overflow, and open a
    /// fresh active file at the configured path.
    ///
    /// `path` stays the active log file at all times; renames run from the
    /// highest generation downwards so nothing is clobbered. Failures here
    /// never panic the logging stack — worst case a rename is skipped and
    /// the file keeps growing until the next check reaps it.
    fn rotate(&mut self) {
        // name.2 <- name.1 first, highest generation first, so nothing is
        // overwritten mid-shift.
        for n in (1..self.max_files as u64).rev() {
            let from = gen_path(&self.path, n);
            if from.exists() {
                let _ = fs::rename(&from, gen_path(&self.path, n + 1));
            }
        }
        // Drop what would become generation max_files+1, then move the
        // current file to generation 1 and start a new active file.
        let _ = fs::remove_file(gen_path(&self.path, self.max_files as u64 + 1));
        let _ = fs::rename(&self.path, gen_path(&self.path, 1));

        match open_append(&self.path) {
            Ok((file, len)) => {
                self.file = file;
                self.current_len = len;
            }
            Err(e) => {
                // Reopening failed — keep the process alive and report
                // loudly; the next write retries through the same path.
                eprintln!("lumina: failed to reopen log file after rotation: {}", e);
            }
        }
    }
}

/// Open a file for appending, creating it if needed.
fn open_append(path: &Path) -> io::Result<(fs::File, u64)> {
    let file = fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)?;
    let len = file.metadata().map(|m| m.len()).unwrap_or(0);
    Ok((file, len))
}

/// Path of generation `n` for an active log file at `path`: the first
/// generation is `path.1`, the second `path.2`, and so on.
fn gen_path(path: &Path, n: u64) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(format!(".{n}"));
    PathBuf::from(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_path() {
        assert_eq!(split_path("/var/log/app.log"), ("/var/log", "app.log"));
        assert_eq!(split_path("logs/app.log"), ("logs", "app.log"));
        assert_eq!(split_path("app.log"), (".", "app.log"));
    }

    #[test]
    fn test_gen_path_suffixes() {
        let p = Path::new("/tmp/lumina.log");
        assert_eq!(gen_path(p, 1), Path::new("/tmp/lumina.log.1"));
        assert_eq!(gen_path(p, 12), Path::new("/tmp/lumina.log.12"));
    }

    #[test]
    fn test_size_rotation_creates_generations() {
        let dir = std::env::temp_dir().join(format!("lumina-rot-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let active = dir.join("test.log");

        let writer = SharedRotatingWriter::new(
            active.to_str().unwrap(),
            &FileLoggingConfig {
                enabled: true,
                path: Some(active.to_string_lossy().to_string()),
                rotation: Some(RotationStrategy::Size),
                max_size_mb: Some(1), // 1 MB — we will get there by many writes
                max_files: Some(3),
            },
            3,
        )
        .unwrap();

        // Simulate reaching the threshold by shrinking the limit is not
        // possible through the config type, so write 1MB in chunks through
        // the MakeWriter interface.
        let chunk = vec![b'x'; 64 * 1024];
        for _ in 0..17 {
            let mut w = writer.clone();
            w.write_all(&chunk).unwrap();
            w.flush().unwrap();
        }

        // 17 * 64KB = 1088KB > 1MB: at least one generation must exist and
        // the active file must have been reopened fresh.
        assert!(
            gen_path(&active, 1).exists(),
            "rotation must produce a .1 generation file"
        );
        let active_len = fs::metadata(&active).unwrap().len();
        assert!(
            active_len < 1024 * 1024,
            "active file must have been rotated before reaching 1MB, is {}",
            active_len
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_rotation_prunes_oldest_generation() {
        let dir = std::env::temp_dir().join(format!("lumina-rot2-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let active = dir.join("t2.log");

        let writer = SharedRotatingWriter::new(
            active.to_str().unwrap(),
            &FileLoggingConfig {
                enabled: true,
                path: Some(active.to_string_lossy().to_string()),
                rotation: Some(RotationStrategy::Size),
                max_size_mb: Some(1),
                max_files: Some(2),
            },
            2,
        )
        .unwrap();

        let chunk = vec![b'y'; 512 * 1024];
        // 6 writes of 512KB with a 1MB cap -> ~3 rotations -> at most
        // max_files(2) generations must survive.
        for _ in 0..6 {
            let mut w = writer.clone();
            w.write_all(&chunk).unwrap();
            w.flush().unwrap();
        }

        assert!(
            !gen_path(&active, 3).exists(),
            "generation 3 must be pruned"
        );
        assert!(
            gen_path(&active, 1).exists() || gen_path(&active, 2).exists(),
            "recent generations must remain"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
