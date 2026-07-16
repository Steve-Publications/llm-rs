//! Binary weight (de)serialization — pure std, little-endian.
//!
//! The book loads real weights from safetensors/GGUF; offline and dependency
//! free we define a minimal custom format so a *trained* `Transformer` can be
//! saved to disk and reloaded for inference. The layout walks the model in the
//! canonical order defined by [`Transformer::weight_matrices`] and
//! [`Transformer::norm_vectors`], so save and load stay in lockstep by
//! construction.
//!
//! File layout (all integers little-endian):
//! ```text
//!   magic         6 bytes  "LLMRSW"
//!   version       u32      = 1
//!   config        10 x u64/u32 fields (see write_config/read_config)
//!   n_matrices    u64
//!   for each matrix:  rows u64, cols u64, data (rows*cols f32 LE)
//!   n_norms       u64
//!   for each norm:    len u64,  data (len f32 LE)
//! ```

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::config::ModelConfig;
use crate::model::Transformer;

const MAGIC: &[u8; 6] = b"LLMRSW";
const VERSION: u32 = 1;

impl Transformer {
    /// Serialize the model (config + all weights + all RMSNorm gammas) to
    /// `path`, creating parent directories as needed.
    pub fn save(&self, path: impl AsRef<Path>) -> io::Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut w = BufWriter::new(File::create(path)?);

        w.write_all(MAGIC)?;
        write_u32(&mut w, VERSION)?;
        write_config(&mut w, &self.config)?;

        let matrices = self.weight_matrices();
        write_u64(&mut w, matrices.len() as u64)?;
        for m in matrices {
            write_u64(&mut w, m.rows as u64)?;
            write_u64(&mut w, m.cols as u64)?;
            write_f32_slice(&mut w, &m.data)?;
        }

        let norms = self.norm_vectors();
        write_u64(&mut w, norms.len() as u64)?;
        for n in norms {
            write_u64(&mut w, n.len() as u64)?;
            write_f32_slice(&mut w, n)?;
        }

        w.flush()
    }

    /// Load a model previously written by [`Self::save`]. The config is read
    /// from the file, an empty structure is allocated, and every weight matrix
    /// and gamma is overwritten from disk (checking shapes match).
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut r = BufReader::new(File::open(path)?);

        let mut magic = [0u8; 6];
        r.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(bad_data("bad magic: not an llm-rs weight file"));
        }
        let version = read_u32(&mut r)?;
        if version != VERSION {
            return Err(bad_data(&format!("unsupported version {version}")));
        }
        let config = read_config(&mut r)?;

        // Allocate the structure; contents are about to be overwritten. Seed is
        // irrelevant since every field is replaced from disk.
        let mut model = Transformer::random(config, 0);

        let n_matrices = read_u64(&mut r)? as usize;
        {
            let mut matrices = model.weight_matrices_mut();
            if n_matrices != matrices.len() {
                return Err(bad_data(&format!(
                    "matrix count mismatch: file {} vs model {}",
                    n_matrices,
                    matrices.len()
                )));
            }
            for m in matrices.iter_mut() {
                let rows = read_u64(&mut r)? as usize;
                let cols = read_u64(&mut r)? as usize;
                if rows != m.rows || cols != m.cols {
                    return Err(bad_data(&format!(
                        "matrix shape mismatch: file {rows}x{cols} vs model {}x{}",
                        m.rows, m.cols
                    )));
                }
                read_f32_into(&mut r, &mut m.data)?;
            }
        }

        let n_norms = read_u64(&mut r)? as usize;
        {
            let mut norms = model.norm_vectors_mut();
            if n_norms != norms.len() {
                return Err(bad_data(&format!(
                    "norm count mismatch: file {} vs model {}",
                    n_norms,
                    norms.len()
                )));
            }
            for n in norms.iter_mut() {
                let len = read_u64(&mut r)? as usize;
                if len != n.len() {
                    return Err(bad_data(&format!(
                        "norm length mismatch: file {len} vs model {}",
                        n.len()
                    )));
                }
                read_f32_into(&mut r, n)?;
            }
        }

        Ok(model)
    }
}

// --- config (de)serialization ---------------------------------------------

fn write_config(w: &mut impl Write, c: &ModelConfig) -> io::Result<()> {
    write_u64(w, c.vocab_size as u64)?;
    write_u64(w, c.num_layers as u64)?;
    write_u64(w, c.hidden_size as u64)?;
    write_u64(w, c.num_heads as u64)?;
    write_u64(w, c.num_kv_heads as u64)?;
    write_u64(w, c.head_dim as u64)?;
    write_u64(w, c.ffn_hidden_dim as u64)?;
    write_u64(w, c.max_context_length as u64)?;
    write_f32(w, c.rope_theta)?;
    write_f32(w, c.rms_norm_eps)?;
    Ok(())
}

fn read_config(r: &mut impl Read) -> io::Result<ModelConfig> {
    Ok(ModelConfig {
        vocab_size: read_u64(r)? as usize,
        num_layers: read_u64(r)? as usize,
        hidden_size: read_u64(r)? as usize,
        num_heads: read_u64(r)? as usize,
        num_kv_heads: read_u64(r)? as usize,
        head_dim: read_u64(r)? as usize,
        ffn_hidden_dim: read_u64(r)? as usize,
        max_context_length: read_u64(r)? as usize,
        rope_theta: read_f32(r)?,
        rms_norm_eps: read_f32(r)?,
    })
}

// --- primitive read/write helpers ------------------------------------------

fn write_u32(w: &mut impl Write, v: u32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_u64(w: &mut impl Write, v: u64) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f32(w: &mut impl Write, v: f32) -> io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

fn write_f32_slice(w: &mut impl Write, data: &[f32]) -> io::Result<()> {
    // Stream in chunks to avoid allocating a full byte copy of large tensors.
    let mut buf = [0u8; 4 * 512];
    for chunk in data.chunks(512) {
        for (i, &v) in chunk.iter().enumerate() {
            buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
        }
        w.write_all(&buf[..chunk.len() * 4])?;
    }
    Ok(())
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut impl Read) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_f32(r: &mut impl Read) -> io::Result<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

fn read_f32_into(r: &mut impl Read, out: &mut [f32]) -> io::Result<()> {
    let mut buf = [0u8; 4 * 512];
    for chunk in out.chunks_mut(512) {
        let bytes = &mut buf[..chunk.len() * 4];
        r.read_exact(bytes)?;
        for (i, v) in chunk.iter_mut().enumerate() {
            let mut b = [0u8; 4];
            b.copy_from_slice(&bytes[i * 4..i * 4 + 4]);
            *v = f32::from_le_bytes(b);
        }
    }
    Ok(())
}

fn bad_data(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;

    #[test]
    fn save_load_roundtrip_preserves_weights() {
        let model = Transformer::random(ModelConfig::tiny(), 123);
        let dir = std::env::temp_dir();
        let path = dir.join("llm_rs_test_roundtrip.llmw");
        model.save(&path).unwrap();
        let loaded = Transformer::load(&path).unwrap();

        // Every weight matrix identical.
        for (a, b) in model.weight_matrices().iter().zip(loaded.weight_matrices()) {
            assert_eq!(a.rows, b.rows);
            assert_eq!(a.cols, b.cols);
            assert_eq!(a.data, b.data);
        }
        // Every gamma identical.
        for (a, b) in model.norm_vectors().iter().zip(loaded.norm_vectors()) {
            assert_eq!(*a, b);
        }
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn rejects_bad_magic() {
        let dir = std::env::temp_dir();
        let path = dir.join("llm_rs_test_badmagic.llmw");
        std::fs::write(&path, b"NOTITALL").unwrap();
        assert!(Transformer::load(&path).is_err());
        let _ = std::fs::remove_file(&path);
    }
}
