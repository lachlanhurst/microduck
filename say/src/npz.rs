//! One float array out of a NumPy `.npz`, and no more of the format than that takes.
//!
//! The voices ship as `voices.npz`: a zip, **stored not deflated** (`np.savez`), of one `.npy`
//! per voice, each a `[rows, 256]` float32 table. Reading it here means the model directory is
//! exactly what the Hub serves, with no conversion step to forget.

use anyhow::{Context, Result, bail};

/// A two-dimensional float32 array.
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Table {
    pub fn row(&self, index: usize) -> &[f32] {
        let index = index.min(self.rows.saturating_sub(1));
        &self.data[index * self.cols..(index + 1) * self.cols]
    }
}

fn u16_at(bytes: &[u8], at: usize) -> Result<usize> {
    let b = bytes.get(at..at + 2).context("truncated zip")?;
    Ok(usize::from(u16::from_le_bytes([b[0], b[1]])))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u64> {
    let b = bytes.get(at..at + 4).context("truncated zip")?;
    Ok(u64::from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])))
}

fn u64_at(bytes: &[u8], at: usize) -> Result<u64> {
    let b = bytes.get(at..at + 8).context("truncated zip")?;
    Ok(u64::from_le_bytes(b.try_into().expect("eight bytes")))
}

/// The bytes of the member called `name`, walking the local file headers from the start.
///
/// NumPy writes every member with the zip64 extra field, the sizes in the header itself set to
/// all ones, so the extra field is where the size is read from.
fn member<'a>(zip: &'a [u8], name: &str) -> Result<&'a [u8]> {
    let mut at = 0usize;
    while zip.get(at..at + 4) == Some(b"PK\x03\x04") {
        let flags = u16_at(zip, at + 6)?;
        let method = u16_at(zip, at + 8)?;
        let mut size = u32_at(zip, at + 18)?;
        let name_len = u16_at(zip, at + 26)?;
        let extra_len = u16_at(zip, at + 28)?;
        let name_at = at + 30;
        let extra_at = name_at + name_len;
        let data_at = extra_at + extra_len;
        let this = zip.get(name_at..extra_at).context("truncated zip")?;
        if flags & 0x08 != 0 {
            bail!("a zip written as a stream (sizes after the data) is not read here");
        }
        if size == 0xFFFF_FFFF {
            // Zip64: records of [id u16, len u16, body]; id 1 holds the real sizes, the
            // uncompressed one first.
            let mut e = extra_at;
            let mut found = false;
            while e + 4 <= data_at {
                let (id, len) = (u16_at(zip, e)?, u16_at(zip, e + 2)?);
                if id == 1 {
                    size = u64_at(zip, e + 4)?;
                    found = true;
                    break;
                }
                e += 4 + len;
            }
            if !found {
                bail!("zip64 member without its size");
            }
        }
        let size = usize::try_from(size).context("member too large")?;
        if this == name.as_bytes() {
            if method != 0 {
                bail!("{name} is compressed; only a stored npz (np.savez) is read here");
            }
            return zip.get(data_at..data_at + size).context("truncated zip");
        }
        at = data_at + size;
    }
    bail!("no {name} in the npz")
}

/// Parse one `.npy`: little-endian float32, C order, two dimensions.
fn npy(bytes: &[u8]) -> Result<Table> {
    if bytes.get(..6) != Some(b"\x93NUMPY") {
        bail!("not an npy");
    }
    let major = *bytes.get(6).context("truncated npy")?;
    let (header_len, header_at) = if major == 1 {
        (u16_at(bytes, 8)?, 10)
    } else {
        (usize::try_from(u32_at(bytes, 8)?)?, 12)
    };
    let header = std::str::from_utf8(
        bytes
            .get(header_at..header_at + header_len)
            .context("truncated npy")?,
    )
    .context("npy header")?;
    if !header.contains("'<f4'") {
        bail!("expected little-endian float32, got {header}");
    }
    if header.contains("'fortran_order': True") {
        bail!("expected C order, got {header}");
    }
    let shape = header
        .split("'shape': (")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .context("npy header has no shape")?;
    let dims: Vec<usize> = shape
        .split(',')
        .map(str::trim)
        .filter(|d| !d.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()
        .context("npy shape")?;
    let [rows, cols] = dims[..] else {
        bail!("expected two dimensions, got {shape}");
    };
    let body = bytes
        .get(header_at + header_len..header_at + header_len + rows * cols * 4)
        .context("npy shorter than its shape")?;
    let data = body
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Ok(Table { rows, cols, data })
}

/// The array saved under `name` (no `.npy`) in the npz at `zip`.
pub fn table(zip: &[u8], name: &str) -> Result<Table> {
    member(zip, &format!("{name}.npy"))
        .and_then(npy)
        .with_context(|| format!("reading {name}"))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A stored zip member the way NumPy writes one: zip64 sizes in the extra field.
    pub(crate) fn stored(name: &str, body: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&[45, 0, 0, 0, 0, 0, 0, 0, 0x21, 0]); // version, flags, method, time, date
        out.extend_from_slice(&[0; 4]); // crc, unread
        out.extend_from_slice(&[0xFF; 8]); // both sizes: see the extra field
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        out.extend_from_slice(&(body.len() as u64).to_le_bytes());
        out.extend_from_slice(body);
        out
    }

    pub(crate) fn npy_of(rows: usize, cols: usize, value: impl Fn(usize, usize) -> f32) -> Vec<u8> {
        let mut header =
            format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}");
        while (10 + header.len() + 1) % 64 != 0 {
            header.push(' ');
        }
        header.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(header.len() as u16).to_le_bytes());
        out.extend_from_slice(header.as_bytes());
        for r in 0..rows {
            for c in 0..cols {
                out.extend_from_slice(&value(r, c).to_le_bytes());
            }
        }
        out
    }

    #[test]
    fn the_second_member_of_a_stored_npz_is_found_and_read() {
        let mut zip = stored("a.npy", &npy_of(2, 3, |_, _| 9.0));
        zip.extend(stored("b.npy", &npy_of(3, 2, |r, c| (r * 10 + c) as f32)));
        zip.extend_from_slice(b"PK\x01\x02 the central directory, which is not read");
        let b = table(&zip, "b").unwrap();
        assert_eq!((b.rows, b.cols), (3, 2));
        assert_eq!(b.row(2), [20.0, 21.0]);
        // Past the end is the last row: a long sentence takes the longest style there is.
        assert_eq!(b.row(99), [20.0, 21.0]);
        assert!(table(&zip, "c").is_err());
    }

    #[test]
    fn a_compressed_member_is_refused_not_misread() {
        let mut zip = stored("a.npy", &npy_of(1, 1, |_, _| 1.0));
        zip[8] = 8; // deflate
        assert!(
            table(&zip, "a")
                .unwrap_err()
                .to_string()
                .contains("reading a")
        );
    }
}
