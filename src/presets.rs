//! Zero-dependency TOML preset loader (`presets.toml`).
//!
//! Format:
//! ```toml
//! [preset_name]
//! desc = "optional description"
//! model = "~/path/to/model.gguf"   # optional; prepends `-m <model>`
//! args = ["--flag", "val"]         # optional; single- or multi-line string array
//! ```
use std::path::{Path, PathBuf};

use crate::die;

const DEFAULT_PRESETS_TOML: &str = include_str!("../presets.toml");

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Preset {
    pub name: String,
    pub desc: String,
    pub model: Option<String>,
    pub args: Vec<String>,
}

impl Preset {
    /// Full expanded CLI argument list (with `~/` expanded to `$HOME/`).
    pub fn expanded_args(&self) -> Vec<String> {
        let mut out = Vec::with_capacity(self.args.len() + 2);
        if let Some(m) = &self.model {
            out.push("-m".to_string());
            out.push(expand_tilde(m));
        }
        for a in &self.args {
            out.push(if a.starts_with("~/") { expand_tilde(a) } else { a.clone() });
        }
        out
    }

    /// Human-readable raw args line (keeping `~` compact).
    pub fn display_args(&self) -> String {
        let mut parts = Vec::with_capacity(self.args.len() + 2);
        if let Some(m) = &self.model {
            parts.push("-m");
            parts.push(m.as_str());
        }
        for a in &self.args {
            parts.push(a.as_str());
        }
        parts.join(" ")
    }
}

pub fn expand_tilde(p: &str) -> String {
    match p.strip_prefix('~') {
        Some(rest) => format!("{}{}", std::env::var("HOME").unwrap_or_default(), rest),
        None => p.to_string(),
    }
}

/// Locate and load `presets.toml`.
/// Search order: explicit `override_path` -> `./presets.toml` -> `<exe_dir>/presets.toml`
/// -> `~/.config/inkling/presets.toml` -> built-in `presets.toml`.
pub fn load_presets(override_path: Option<&str>) -> (String, Vec<Preset>) {
    if let Some(p) = override_path {
        let ep = expand_tilde(p);
        let text = std::fs::read_to_string(&ep).unwrap_or_else(|e| die!("--preset-file {ep}: {e}"));
        let list = parse_presets_toml(&text).unwrap_or_else(|e| die!("{ep}: {e}"));
        return (ep, list);
    }
    let mut candidates: Vec<PathBuf> = vec![PathBuf::from("presets.toml")];
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        candidates.push(dir.join("presets.toml"));
    }
    candidates.push(PathBuf::from(expand_tilde("~/.config/inkling/presets.toml")));
    for c in candidates {
        if c.is_file() {
            let src = c.to_string_lossy().into_owned();
            let text = std::fs::read_to_string(&c).unwrap_or_else(|e| die!("{src}: {e}"));
            let list = parse_presets_toml(&text).unwrap_or_else(|e| die!("{src}: {e}"));
            return (src, list);
        }
    }
    let list = parse_presets_toml(DEFAULT_PRESETS_TOML).unwrap_or_else(|e| die!("built-in presets.toml: {e}"));
    ("built-in presets.toml".to_string(), list)
}

pub fn print_presets(source: &str, presets: &[Preset]) {
    println!("Presets from {source} (use -P NAME or --preset NAME; trailing flags override):");
    for p in presets {
        println!("  {:<15} {}", p.name, p.desc);
        println!("  {:<15}   {}", "", p.display_args());
    }
}

/// Expand `-P NAME`, `--preset NAME`, `--preset-file FILE`, and `--presets` in `raw` argv.
/// Returns `None` if `--presets` or `--preset list` was requested (already printed).
pub fn expand_argv(raw: &[String]) -> Option<Vec<String>> {
    let mut preset_file: Option<String> = None;
    let mut has_preset_flag = false;
    let mut i = 1;
    while i < raw.len() {
        match raw[i].as_str() {
            "--preset-file" => {
                let Some(p) = raw.get(i + 1) else {
                    die!("--preset-file: missing path");
                };
                preset_file = Some(p.clone());
                i += 2;
            }
            "--presets" | "-P" | "--preset" => {
                has_preset_flag = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    if !has_preset_flag && preset_file.is_none() {
        return Some(raw.to_vec());
    }
    let (source, presets) = load_presets(preset_file.as_deref());
    let mut out = Vec::with_capacity(raw.len() + 12);
    out.push(raw[0].clone());
    let mut i = 1;
    while i < raw.len() {
        match raw[i].as_str() {
            "--preset-file" => {
                i += 2;
            }
            "--presets" => {
                print_presets(&source, &presets);
                return None;
            }
            "-P" | "--preset" => {
                let Some(name) = raw.get(i + 1) else {
                    die!("{}: missing preset name (use --presets to list)", raw[i]);
                };
                if name == "list" {
                    print_presets(&source, &presets);
                    return None;
                }
                let Some(p) = presets.iter().find(|p| p.name == name.as_str()) else {
                    die!("unknown preset '{name}' in {source} (use --presets to list)");
                };
                out.extend(p.expanded_args());
                i += 2;
            }
            _ => {
                out.push(raw[i].clone());
                i += 1;
            }
        }
    }
    Some(out)
}

pub fn parse_presets_toml(input: &str) -> Result<Vec<Preset>, String> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let mut line = 1usize;
    let mut presets: Vec<Preset> = Vec::new();
    let mut cur: Option<Preset> = None;

    let skip_ws_and_comments = |pos: &mut usize, line: &mut usize, skip_nl: bool| {
        while *pos < bytes.len() {
            match bytes[*pos] {
                b' ' | b'\t' | b'\r' => *pos += 1,
                b'\n' if skip_nl => {
                    *pos += 1;
                    *line += 1;
                }
                b'#' => {
                    while *pos < bytes.len() && bytes[*pos] != b'\n' {
                        *pos += 1;
                    }
                }
                _ => break,
            }
        }
    };

    let parse_str = |pos: &mut usize, line: &mut usize| -> Result<String, String> {
        let q = *bytes.get(*pos).ok_or_else(|| format!("line {line}: expected string"))?;
        if q != b'"' && q != b'\'' {
            return Err(format!("line {line}: expected quoted string"));
        }
        *pos += 1;
        let mut s = String::new();
        while *pos < bytes.len() {
            let b = bytes[*pos];
            *pos += 1;
            if b == q {
                return Ok(s);
            }
            if b == b'\n' {
                return Err(format!("line {line}: unterminated string"));
            }
            if q == b'"' && b == b'\\' {
                let esc = *bytes.get(*pos).ok_or_else(|| format!("line {line}: trailing backslash"))?;
                *pos += 1;
                match esc {
                    b'"' => s.push('"'),
                    b'\\' => s.push('\\'),
                    b'n' => s.push('\n'),
                    b't' => s.push('\t'),
                    b'r' => s.push('\r'),
                    other => return Err(format!("line {line}: unsupported escape \\{}", other as char)),
                }
            } else {
                s.push(b as char);
            }
        }
        Err(format!("line {line}: unterminated string"))
    };

    loop {
        skip_ws_and_comments(&mut pos, &mut line, true);
        if pos >= bytes.len() {
            break;
        }
        if bytes[pos] == b'[' {
            if let Some(p) = cur.take() {
                presets.push(p);
            }
            pos += 1;
            skip_ws_and_comments(&mut pos, &mut line, false);
            let name = if bytes.get(pos).is_some_and(|&b| b == b'"' || b == b'\'') {
                parse_str(&mut pos, &mut line)?
            } else {
                let start = pos;
                while pos < bytes.len() && !matches!(bytes[pos], b']' | b' ' | b'\t' | b'\n' | b'\r') {
                    pos += 1;
                }
                std::str::from_utf8(&bytes[start..pos]).map_err(|e| format!("line {line}: {e}"))?.to_string()
            };
            if name.is_empty() {
                return Err(format!("line {line}: empty preset name"));
            }
            skip_ws_and_comments(&mut pos, &mut line, false);
            if bytes.get(pos) != Some(&b']') {
                return Err(format!("line {line}: expected ']'"));
            }
            pos += 1;
            cur = Some(Preset { name, ..Default::default() });
            continue;
        }

        let start = pos;
        while pos < bytes.len() && !matches!(bytes[pos], b'=' | b' ' | b'\t' | b'\n' | b'\r') {
            pos += 1;
        }
        let key = std::str::from_utf8(&bytes[start..pos]).map_err(|e| format!("line {line}: {e}"))?;
        skip_ws_and_comments(&mut pos, &mut line, false);
        if bytes.get(pos) != Some(&b'=') {
            return Err(format!("line {line}: expected '=' after '{key}'"));
        }
        pos += 1;
        skip_ws_and_comments(&mut pos, &mut line, false);

        let p = cur.as_mut().ok_or_else(|| format!("line {line}: key '{key}' outside [preset] section"))?;
        match key {
            "desc" => p.desc = parse_str(&mut pos, &mut line)?,
            "model" => p.model = Some(parse_str(&mut pos, &mut line)?),
            "args" => {
                if bytes.get(pos) != Some(&b'[') {
                    return Err(format!("line {line}: 'args' must be a [...] array"));
                }
                pos += 1;
                let mut arr = Vec::new();
                loop {
                    skip_ws_and_comments(&mut pos, &mut line, true);
                    if bytes.get(pos) == Some(&b']') {
                        pos += 1;
                        break;
                    }
                    arr.push(parse_str(&mut pos, &mut line)?);
                    skip_ws_and_comments(&mut pos, &mut line, true);
                    if bytes.get(pos) == Some(&b',') {
                        pos += 1;
                    } else if bytes.get(pos) != Some(&b']') {
                        return Err(format!("line {line}: expected ',' or ']' in args array"));
                    }
                }
                p.args = arr;
            }
            other => return Err(format!("line {line}: unknown key '{other}' (expected desc, model, or args)")),
        }
    }
    if let Some(p) = cur {
        presets.push(p);
    }
    let _ = Path::new("");
    Ok(presets)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_builtin_presets_toml() {
        let presets = parse_presets_toml(DEFAULT_PRESETS_TOML).expect("built-in presets.toml valid");
        assert!(presets.iter().any(|p| p.name == "qwen"));
        assert!(presets.iter().any(|p| p.name == "inkling"));
        let q = presets.iter().find(|p| p.name == "qwen").unwrap();
        assert!(q.model.is_some());
        assert!(q.args.contains(&"--dflash-q4".to_string()));
    }

    #[test]
    fn parses_multiline_array_and_comments() {
        let src = r#"
# comment
[my-preset]
desc = "test preset"
model = "~/m.gguf"
args = [
  "--dflash", # inline comment
  '~/df',
  "--draft", "7",
]
"#;
        let ps = parse_presets_toml(src).unwrap();
        assert_eq!(ps.len(), 1);
        assert_eq!(ps[0].name, "my-preset");
        assert_eq!(ps[0].args, vec!["--dflash", "~/df", "--draft", "7"]);
    }
}
