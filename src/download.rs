//! Fetch only the published files used by the expanded preset, never arbitrary CLI paths.
use inkling::presets::expand_tilde;
use std::fs::{self, File};
use std::io::{self, IsTerminal};
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Clone, Copy)]
struct Repo {
    dir: &'static str,
    resolve: &'static str,
}

#[derive(Clone, Copy)]
struct Blob {
    repo: Repo,
    name: &'static str,
    bytes: u64,
    sha256: &'static str,
}

impl Repo {
    const fn file(self, name: &'static str, bytes: u64, sha256: &'static str) -> Blob {
        Blob { repo: self, name, bytes, sha256 }
    }
}

impl Blob {
    fn matches(&self, relative: &Path) -> bool {
        relative.strip_prefix(self.repo.dir).is_ok_and(|name| name == Path::new(self.name))
    }
}

const INKLING: Repo = Repo {
    dir: "Inkling-2-Mini-GGUF",
    resolve: "ggml-org/Inkling-2-Mini-GGUF/resolve/0bdc580634ceac4c4d921f452777bf44228de9af",
};
const INKLING_GSQ: Repo = Repo {
    dir: "Inkling-2-Mini-GSQ-RCO-GGUF",
    resolve: "ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF/resolve/f0da1097633dd7c2f5733e4077cff861be122245",
};
const GLIMMER: Repo = Repo {
    dir: "Muse-Glimmer-1.5-30B-GGUF",
    resolve: "meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa",
};
const NANO: Repo = Repo {
    dir: "NemoChonk-Nano-95B-A7B-GGUF",
    resolve: "AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/resolve/bba6846a4e3ac82f21905d03d70607fab2810fda",
};
const QWEN: Repo = Repo {
    dir: "Qwen4-35B-A3B-GGUF",
    resolve: "ggml-org/Qwen4-35B-A3B-GGUF/resolve/06c1bf24df22f0045948928730f4ac8169a81f30",
};
const FLASH: Repo = Repo {
    dir: "Qwen3.8-Flash-Next-GSQ-RCO-GGUF",
    resolve: "ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09",
};
const IQ2: Repo = Repo {
    dir: "Qwen4-35B-A3B-GSQ-RCO-GGUF",
    resolve: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/0742705378427bf2655f4cfbbfa4cc1a03d37a97",
};
const IQ2_1207: Repo = Repo {
    dir: "Qwen4-35B-A3B-GSQ-RCO-GGUF/mtp-1207",
    resolve: "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/resolve/38e9fe264223145a2c0b52e77d569da0a1161e9f",
};
const IQ2_FIRST: &str = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00001-of-00002.gguf";
const IQ2_SECOND: &str = "Qwen4-35B-A3B-GSQ-RCO-IQ2_S-00002-of-00002.gguf";
const Q8_TABLE: Blob = IQ2.file("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616,
    "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e");
const BF16_TABLE: Blob = Repo { dir: IQ2.dir, resolve: IQ2_1207.resolve }.file(
    "ngram/Qwen4-35B-A3B-ngram-BF16.gguf", 40960917696,
    "7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49");

// The first file in each group is the preset's -m argument. DASLab publishes
// the shared IQ2_S second shard separately, under ngram/ rather than its split name.
const MODELS: &[&[Blob]] = &[
    &[INKLING.file("Inkling-2-Mini-NVFP4.gguf", 17627963488,
        "d4fcaf47c7f3efbbe057bcf2e516076b7a517017308284b2032c92851edfbd37")],
    &[INKLING_GSQ.file("Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf", 9792516224,
        "df264db473adf61660f1968726646a73599e295e882d6a120f675363bd8179e0")],
    &[INKLING_GSQ.file("Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf", 11425259648,
        "8a3515374c3cd9b65a1677b17e805bb1e32df8e98756e5f0d2fe1837d62aa4cb")],
    &[GLIMMER.file("Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 15686273440,
        "ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91")],
    &[NANO.file("NemoChonk-Nano-95B-A7B-Preview-IQ1_S/NemoChonk-Nano-95B-A7B-Preview-IQ1_S.gguf", 23913363968,
        "635b100958af1d1f13f8a3f37deed33a9dde0a88d63d0b8f1878958e1f75b4ca")],
    &[
        QWEN.file("Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf", 10948256,
            "6461af7b5ba3b888925e85cfbd15834705e30e69234c528963170b1ee051efd1"),
        QWEN.file("Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf", 23459811904,
            "71b83f6501e5356adffa7ae5c4dbb485018e2c47b9c1784b44d903cc31af174f"),
        QWEN.file("Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf", 4393913760,
            "92caba995e51efe9f9ccca4752f14d4cf753d893e7ed57d5d171483f66a86f8f"),
    ],
    &[
        QWEN.file("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 10948032,
            "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c"),
        QWEN.file("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", 27989660224,
            "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634"),
        QWEN.file("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf", 4897230240,
            "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7"),
    ],
    &[
        FLASH.file("Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf", 37623740192,
            "69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720"),
        FLASH.file("Q2_0/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00002-of-00002.gguf", 28800138432,
            "316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113"),
    ],
    &[IQ2.file(IQ2_FIRST, 13386391840, "69d0b85a261668d35177ec19c25cbbc813554febd217c8245ae47c21ed9f03e3")],
    &[IQ2_1207.file(IQ2_FIRST, 13386391840, "d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11")],
];

const INKLING_DFLASH: Repo = Repo {
    dir: "Inkling-2-Mini-DFlash2",
    resolve: "incoai/Inkling-2-Mini-DFlash2/resolve/4f9088ea66c21f2b99ed657d1941c306b03e84d2",
};
const QWEN_DFLASH: Repo = Repo {
    dir: "Qwen4-35B-A3B-Dflash2",
    resolve: "RadixArk/Qwen4-35B-A3B-Dflash2/resolve/162f0a55c9d0649a91eaf7d4514df15f6c5c95c8",
};
const FLASH_DFLASH: Repo = Repo {
    dir: "Qwen3.8-Flash-Next-DFlash2",
    resolve: "incoai/Qwen3.8-Flash-Next-DFlash2/resolve/a22a1744e85c17364dcc54a6a420af7135d4c7f6",
};
const DFLASH: &[&[Blob]] = &[
    &[
        INKLING_DFLASH.file("config.json", 1311, "d094e435eb939e01fca6297f637c5af35e3da4b552f8e1ab0a181cd278a1cefa"),
        INKLING_DFLASH.file("model.safetensors", 989975616,
            "217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee"),
    ],
    &[
        QWEN_DFLASH.file("config.json", 2072, "62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f"),
        QWEN_DFLASH.file("model.safetensors", 790326352,
            "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"),
    ],
    &[
        FLASH_DFLASH.file("config.json", 1236, "2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9"),
        FLASH_DFLASH.file("model.safetensors", 1206140008,
            "d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f"),
    ],
];
const GLIMMER_DFLASH: Blob = GLIMMER.file("dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", 1883980192,
    "f60ab6dee1087d830cea161e8b9aa0190fe4e1dd857a78caa892aa2664f461d2");
const PROJECTORS: &[Blob] = &[
    GLIMMER.file("mmproj-Muse-Glimmer-1.5-30B-INT4.gguf", 1664293760,
        "7b7ccaf0d05732d42c6c41add16616086cffdf426c7c55b9460db82429da2827"),
    NANO.file("mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", 3375478720,
        "89b57b7d5c2a9b0085b7ea87cef42567d34dcf51c0918cce0d7f29bcd18fc4fd"),
];
const MTP: &[Blob] = &[
    QWEN.file("mtp-Qwen4-35B-A3B-Q8_0.gguf", 2006806176,
        "665a2bdff3350c3fece326cb27c93d181ef1a24eeaf7490cc07b9127714ab0e4"),
    Repo {
        dir: "NemoChonk-Nano-95B-A7B-chonk-GGUF",
        resolve: "V3sr/NemoChonk-Nano-95B-A7B-chonk-GGUF/resolve/649a2530021bdb01180685b5c223af1cac309688",
    }.file("mtp-NemoChonk-Nano-Q3Kout-Q2Kexp.gguf", 1928586464,
        "62d56f8c3599cdc8299c33f05ce162053ca425027100b1edefb8ef8080f9069e"),
    Repo {
        dir: "Qwen3.8-Flash-Next-MTP-shared-Q4_K_M-GGUF",
        resolve: "unsloth/Qwen3.8-Flash-Next-GGUF/resolve/f5d175de2cf7f720d45d6064019a81fcf056e986",
    }.file("MTP/mtp-Qwen3.8-Flash-Next-shared-Q4_K_M.gguf", 1907151936,
        "f521868a9e143718bef513772f6e04d9642551e362cf2439636d2abdbd149dfc"),
    Repo {
        dir: "Qwen3.8-Flash-Next-MTP-Q8_0-GGUF",
        resolve: "agentionai/Qwen3.8-Flash-Next-MTP-Q8_0-GGUF/resolve/a6f229cc2db7bee33fb1c1bbd5b646fc6c74a0ae",
    }.file("Qwen3.8-Flash-Next-MTP-Q8_0.gguf", 4135893408,
        "554f3d1230cc1a8e2d63e3322f113218f3e052156d98328e9f21fb97db48af7f"),
];

#[derive(Default)]
struct Plan {
    files: Vec<Blob>,
    table_link: Option<PathBuf>,
}

fn plan(argv: &[String], root: &Path) -> Result<Plan, String> {
    let mut plan = Plan::default();
    let (mut model, mut ple, mut mtp, mut dflash, mut projector) = ("", None, "", Some(""), "");
    let (mut draft, mut batch) = (1, 512);
    let mut args = argv.iter().skip(1).map(String::as_str).peekable();
    while let Some(flag) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{flag}: missing value"));
        match flag {
            "-m" => model = value()?,
            "--ple" => ple = Some(value()?),
            "--mtp" => mtp = value()?,
            "--dflash" => dflash = args.next_if(|s| !s.starts_with('-')),
            "--mmproj" => projector = value()?,
            "--draft" | "--draft-n" | "--ubatch" => {
                let n = value()?.parse::<usize>().map_err(|_| format!("{flag}: not a number"))?;
                if flag == "--ubatch" { batch = n } else { draft = n }
            }
            // Prompt text and filenames can themselves look like flags.
            "-p" | "-f" | "--chat" | "--image" | "--ids" | "--ids-out" | "--logits" | "--dump"
            | "--dump-only" | "--trace-experts" | "--serve" => { value()?; }
            _ => {}
        }
    }
    let relative = |s: &str| Path::new(&expand_tilde(s)).strip_prefix(root).ok().map(Path::to_owned);
    let Some(path) = relative(model) else { return Ok(plan) };
    let Some(&group) = MODELS.iter().find(|files| files[0].matches(&path)) else { return Ok(plan) };
    plan.files.extend_from_slice(group);
    if let Some(table) = ple {
        if group.len() == 2 {
            plan.files.truncate(1);
        }
        if let Some(path) = relative(table) {
            plan.files.extend([Q8_TABLE, BF16_TABLE].into_iter().filter(|b| b.matches(&path)));
        }
    } else if group[0].name == IQ2_FIRST {
        plan.table_link = Some(root.join(group[0].repo.dir).join(IQ2_SECOND));
    }
    let inkling = group[0].repo.dir == INKLING.dir || group[0].repo.dir == INKLING_GSQ.dir;
    let dflash = match dflash {
        Some(path) => path,
        None if inkling => super::K_DEFAULT_DFLASH_DIR,
        None => return Err("--dflash: missing path".into()),
    };
    if draft > 0 && (batch > 1 || inkling) {
        // Qwen chooses DFlash ahead of MTP, even if --mtp came last.
        if !dflash.is_empty() {
            if let Some(path) = relative(dflash) {
                if GLIMMER_DFLASH.matches(&path) {
                    plan.files.push(GLIMMER_DFLASH);
                } else if let Some(files) = DFLASH.iter().find(|files| path == Path::new(files[0].repo.dir)) {
                    plan.files.extend_from_slice(files);
                }
            }
        } else if let Some(path) = relative(mtp) {
            plan.files.extend(MTP.iter().filter(|b| b.matches(&path)));
        }
    }
    if let Some(path) = relative(projector) {
        plan.files.extend(PROJECTORS.iter().filter(|b| b.matches(&path)));
    }
    Ok(plan)
}

/// Download missing preset weights. Leave user-supplied paths and complete local files alone.
pub fn ensure(argv: &[String]) -> Result<(), String> {
    let root = PathBuf::from(expand_tilde("~/models"));
    let plan = plan(argv, &root)?;
    let offline = ["INKLING_OFFLINE", "HF_HUB_OFFLINE"].iter().any(|key| {
        std::env::var(key).is_ok_and(|s| matches!(s.to_ascii_lowercase().as_str(), "1" | "yes" | "true" | "on"))
    });
    for blob in plan.files {
        fetch(&root, blob, offline)?;
    }
    if let Some(link) = plan.table_link {
        let ready = || complete(&link, Q8_TABLE.bytes).map_err(|e| format!("{}: {e}", link.display()));
        if !ready()? {
            let table = fetch(&root, Q8_TABLE, offline)?;
            // Another process may have linked it, or fetching the table repaired a dangling link.
            match std::os::unix::fs::symlink(&table, &link) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists && ready()? => {}
                Err(e) => return Err(format!("linking {} to {}: {e}", link.display(), table.display())),
            }
        }
    }
    Ok(())
}

fn complete(path: &Path, bytes: u64) -> io::Result<bool> {
    match fs::metadata(path) {
        Ok(m) if m.is_file() && m.len() == bytes => Ok(true),
        Ok(m) => Err(io::Error::other(format!(
            "expected a {bytes}-byte file, found {} bytes; move it aside to download a fresh copy", m.len()
        ))),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(e) => Err(e),
    }
}

fn fetch(root: &Path, blob: Blob, offline: bool) -> Result<PathBuf, String> {
    let path = root.join(blob.repo.dir).join(blob.name);
    install(&path, blob, offline).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(path)
}

fn install(path: &Path, blob: Blob, offline: bool) -> io::Result<()> {
    if complete(path, blob.bytes)? {
        return Ok(());
    }
    let part = path.with_added_extension("part");
    if offline && !part.try_exists()? {
        return Err(io::Error::other("missing model file, downloads disabled by offline mode"));
    }
    let dir = path.parent().expect("model files have a parent directory");
    fs::create_dir_all(dir)?;
    // Serialize concurrent starters without leaving a stale lockfile on interruption.
    let lock = File::open(dir)?;
    lock.lock()?;
    if complete(path, blob.bytes)? {
        return Ok(());
    }
    let out = File::options().append(true).create(!offline).custom_flags(libc::O_NOFOLLOW).open(&part)?;
    let meta = out.metadata()?;
    if !meta.is_file() || meta.nlink() != 1 {
        return Err(io::Error::other("expected an unshared regular .part file"));
    }
    let offset = meta.len();
    if offset < blob.bytes {
        if offline {
            return Err(io::Error::other("incomplete download, offline mode enabled"));
        }
        eprintln!("Downloading {} ({offset}/{} bytes)", path.display(), blob.bytes);
        let url = format!("https://huggingface.co/{}/{}", blob.repo.resolve, blob.name);
        let progress = if io::stderr().is_terminal() { "--progress-bar" } else { "--silent" };
        let status = Command::new("curl")
            .args(["-q", "--fail", "--location", "--proto", "=https", "--connect-timeout", "30",
                progress, "--show-error", "--continue-at", &offset.to_string(), &url])
            .stdout(out)
            .status().map_err(|e| io::Error::other(format!("starting curl: {e}")))?;
        if !status.success() {
            return Err(io::Error::other(format!("curl {status}; run again to resume")));
        }
    }
    let file = File::open(&part)?;
    let bytes = file.metadata()?.len();
    if bytes < blob.bytes {
        return Err(io::Error::other(format!("received {bytes}/{} bytes; run again to resume", blob.bytes)));
    }
    let sum = Command::new("sha256sum").stdin(file).output()
        .map_err(|e| io::Error::other(format!("starting sha256sum: {e}")))?;
    if !sum.status.success() {
        return Err(io::Error::other(format!("sha256sum: {}", String::from_utf8_lossy(&sum.stderr))));
    }
    if bytes != blob.bytes || !sum.stdout.starts_with(blob.sha256.as_bytes()) {
        fs::remove_file(part)?;
        return Err(io::Error::other("SHA-256 mismatch; removed corrupt download, run again to retry"));
    }
    fs::rename(part, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn selection(name: &str, extra: &[&str]) -> Plan {
        let presets = inkling::presets::parse_presets_toml(include_str!("../presets.toml")).unwrap();
        let mut argv = vec!["inkling".to_owned()];
        argv.extend(presets.iter().find(|p| p.name == name).unwrap().expanded_args());
        argv.extend(extra.iter().map(|s| s.to_string()));
        plan(&argv, Path::new(&expand_tilde("~/models"))).unwrap()
    }

    #[test]
    fn overrides_leave_custom_paths_alone_and_skip_disabled_drafters() {
        assert!(selection("qwen", &["-m", "/tmp/model.gguf"]).files.is_empty());
        for extra in [["--draft-n", "0"], ["--ubatch", "1"], ["--dflash", "/tmp/custom"]] {
            let p = selection("qwen", &extra);
            assert_eq!(p.files.len(), 3);
            assert!(p.files[2].name.ends_with("00003-of-00003.gguf"));
        }
        assert_eq!(selection("nano-mtp", &["--draft", "0"]).files.len(), 1);
        let p = selection("flash", &["--draft", "0", "--draft", "4", "-p", "--draft"]);
        assert_eq!(p.files[2].name, "config.json");
        assert_eq!(p.files[3].name, "model.safetensors");
    }

    #[test]
    fn inkling_optional_dflash_uses_the_default_only_for_inkling() {
        let p = selection("inkling-iq3-s", &["--dflash", "--suffix"]);
        assert_eq!(p.files[0].name, "Inkling-2-Mini-GSQ-RCO-IQ3_S.gguf");
        assert_eq!(p.files[1].repo.dir, INKLING_DFLASH.dir);
        assert_eq!(p.files[2].name, "model.safetensors");
        assert!(selection("qwen", &[]).files.iter().all(|f| f.repo.dir != INKLING_DFLASH.dir));
    }

    #[test]
    fn glimmer_plain_keeps_the_projector_and_skips_the_draft() {
        let args = ["inkling", "-m", "~/models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "--dflash", "~/models/Muse-Glimmer-1.5-30B-GGUF/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
            "--mmproj", "~/models/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf",
            "--draft", "7", "--draft", "0"].map(str::to_owned);
        let root = PathBuf::from(expand_tilde("~/models"));
        let full = plan(&args[..args.len() - 2], &root).unwrap();
        assert_eq!(full.files[1].name, GLIMMER_DFLASH.name);
        let plain = plan(&args, &root).unwrap();
        assert_eq!(plain.files.len(), 2);
        assert!(plain.files[1].name.starts_with("mmproj-"));
    }

    #[test]
    fn ple_replaces_the_default_second_shard_even_for_custom_tables() {
        let p = selection("qwen-iq2s-1207", &[]);
        assert!(p.table_link.unwrap().ends_with(Path::new("mtp-1207").join(IQ2_SECOND)));
        let p = selection("qwen-iq2s-bf16", &[]);
        assert!(p.table_link.is_none());
        assert_eq!(p.files[1].name, BF16_TABLE.name);
        let p = selection("qwen-iq2s-bf16", &["--ple", "/tmp/table.gguf"]);
        assert!(p.table_link.is_none());
        assert_eq!(p.files.len(), 1);
    }

    #[test]
    fn offline_recovery_only_publishes_verified_parts() {
        let dir = std::env::temp_dir().join(format!("inkling-download-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let blob = QWEN.file("tiny", 3, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        let path = dir.join(blob.name);
        let part = dir.join("tiny.part");
        fs::write(&part, b"ab").unwrap();
        assert!(install(&path, blob, true).is_err());
        assert_eq!(fs::read(&part).unwrap(), b"ab");
        fs::write(&part, b"bad").unwrap();
        assert!(install(&path, blob, true).is_err());
        assert!(!path.exists() && !part.exists());
        fs::write(&part, b"abc").unwrap();
        install(&path, blob, true).unwrap();
        assert!(!part.exists());
        assert_eq!(fs::read(&path).unwrap(), b"abc");
        // Never overwrite an existing final file, even if it is truncated.
        fs::write(&path, b"ab").unwrap();
        fs::write(&part, b"abc").unwrap();
        assert!(install(&path, blob, true).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"ab");
        fs::remove_dir_all(dir).unwrap();
    }
}
