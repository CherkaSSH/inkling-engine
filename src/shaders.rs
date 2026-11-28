use std::collections::HashMap;
use std::sync::LazyLock;

include!(concat!(env!("OUT_DIR"), "/shader_registry.rs"));

static INDEX: LazyLock<HashMap<&'static str, &'static [u8]>> =
    LazyLock::new(|| SHADER_BLOBS.iter().copied().collect());

pub fn find_shader(name: &str) -> Option<&'static [u32]> {
    let bytes = *INDEX.get(name)?;
    assert!(bytes.len() % 4 == 0 && bytes.as_ptr().align_offset(4) == 0);
    // SAFETY: build.rs aligns every embedded blob to 4 bytes and asserts len % 4 == 0.
    Some(unsafe { std::slice::from_raw_parts(bytes.as_ptr() as *const u32, bytes.len() / 4) })
}
