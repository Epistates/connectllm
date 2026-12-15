//! Read-only scanner for the local Hugging Face hub cache (`models--{org}--{name}` directories).
//!
//! [`HfCache`] finds cached repositories and snapshots, reads each snapshot's `config.json`
//! for architecture and context-window details, and lists its GGUF files with their
//! quantization inferred from the file name. Nothing is downloaded and nothing in the cache is
//! modified; the scanner only reads files.
//!
//! Repository IDs and file names supplied by callers are validated before they become paths:
//! `..`, absolute paths, backslashes and NUL bytes are rejected, so a lookup cannot leave the
//! cache directory through its arguments. A snapshot file (config, tokenizer or GGUF) is used
//! only if it resolves inside its own repository: a symlink must point into the repository's
//! `blobs/` directory, and a regular file must sit under its `snapshots/`, so a planted link
//! cannot make the scanner read or report a file elsewhere. Config files larger than 8 MiB are
//! not read.

use connectllm_core::{LlmError, LocalModelInstance};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Component, Path, PathBuf};
use std::time::SystemTime;

const MAX_CONFIG_JSON_BYTES: u64 = 8 * 1024 * 1024;
const MAX_REF_FILE_BYTES: u64 = 4096;
const MAX_CONTEXT_SENTINEL: u64 = 100_000_000;
const MAX_GGUF_WALK_DEPTH: usize = 4;

const GGUF_QUANT_TAGS: &[&str] = &[
    "IQ2_XXS", "IQ3_XXS", "Q3_K_XL", "Q4_K_XL", "Q5_K_XL", "Q6_K_XL", "Q8_K_XL", "IQ1_S", "IQ1_M",
    "IQ2_XS", "IQ2_S", "IQ2_M", "IQ3_XS", "IQ3_S", "IQ3_M", "IQ4_NL", "IQ4_XS", "Q2_K_S", "Q2_K_L",
    "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M", "Q4_K_L", "Q5_K_S", "Q5_K_M", "Q5_K_L",
    "Q2_K", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q6_K", "Q8_0", "TQ1_0", "TQ2_0", "MXFP4", "BF16",
    "FP16", "FP32", "F16", "F32",
];

/// The fields of a Hugging Face `config.json` that describe a model's shape.
///
/// Each field is read from the top level, or from a nested `text_config` object (as
/// multimodal models use) when the top level lacks it. Missing fields are `None` or empty.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct HfModelConfig {
    /// The `model_type` (for example `llama` or `qwen2`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_type: Option<String>,
    /// The `architectures` class names (for example `LlamaForCausalLM`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub architectures: Vec<String>,
    /// `max_position_embeddings`, in tokens; values outside 1 to 100,000,000 are ignored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_position_embeddings: Option<u64>,
    /// The context window in tokens: `max_position_embeddings`, else the first of
    /// `n_positions`, `max_seq_len`, `seq_length`, `max_sequence_length`, `n_ctx` and
    /// `model_max_length` within 1 to 100,000,000.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_window: Option<u64>,
    /// `vocab_size`, in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab_size: Option<u64>,
    /// The hidden dimension (`hidden_size`, `n_embd` or `d_model`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hidden_size: Option<u64>,
    /// The number of transformer layers (`num_hidden_layers` or `n_layer`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_hidden_layers: Option<u64>,
    /// The number of attention heads (`num_attention_heads` or `n_head`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_attention_heads: Option<u64>,
    /// The number of key/value heads (`num_key_value_heads`), for grouped-query attention.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub num_key_value_heads: Option<u64>,
    /// The weight data type (`torch_dtype` or `dtype`, for example `bfloat16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub torch_dtype: Option<String>,
}

/// A GGUF file in a cached snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfGgufFile {
    /// The path relative to the snapshot directory, with `/` separators.
    pub filename: String,
    /// The absolute path of the file (usually a symlink into the repository's `blobs`).
    pub path: PathBuf,
    /// The size of the file the path resolves to, in bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_bytes: Option<u64>,
    /// The quantization tag found in the file name (for example `Q4_K_M` or `BF16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantization: Option<String>,
}

/// A GGUF file together with the repository and snapshot it belongs to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfCachedGguf {
    /// The repository ID (`org/name`).
    pub repo_id: String,
    /// The snapshot's commit hash.
    pub revision: String,
    /// The file.
    pub file: HfGgufFile,
}

/// One cached snapshot of a Hugging Face model repository.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HfCachedModel {
    /// The repository ID (`org/name`, or `name` for repositories without an owner).
    pub repo_id: String,
    /// The snapshot's commit hash.
    pub revision: String,
    /// The refs (`main`, branch or tag names) that point at this snapshot, sorted.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ref_names: Vec<String>,
    /// The snapshot directory (`{hub}/models--{org}--{name}/snapshots/{revision}`).
    pub snapshot_dir: PathBuf,
    /// The snapshot's `config.json`, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_path: Option<PathBuf>,
    /// The parsed `config.json`; `None` when it is missing, too large or not valid JSON.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<HfModelConfig>,
    /// The snapshot's `tokenizer.json`, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_path: Option<PathBuf>,
    /// The snapshot's `tokenizer_config.json`, when present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tokenizer_config_path: Option<PathBuf>,
    /// The GGUF files in the snapshot (up to four directories deep), sorted by file name.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub gguf_files: Vec<HfGgufFile>,
}

impl HfCachedModel {
    /// The context window in tokens from `config.json`, when it states one.
    pub fn context_window(&self) -> Option<u64> {
        self.config
            .as_ref()
            .and_then(|c| c.context_window.or(c.max_position_embeddings))
    }

    /// This model as a `LocalModelInstance`: the repository ID, the first GGUF file's
    /// quantization and the context window. Load state and memory fields are left at their
    /// defaults.
    pub fn to_local_model_instance(&self) -> LocalModelInstance {
        let mut instance = LocalModelInstance::default();
        instance.id = self.repo_id.clone();
        instance.quantization = self.gguf_files.first().and_then(|g| g.quantization.clone());
        instance.active_context_window = self.context_window();
        instance
    }
}

/// The hub cache directory the Hugging Face tools use, from the environment.
///
/// The first of these that is set and not blank wins: `HF_HUB_CACHE`, the legacy
/// `HUGGINGFACE_HUB_CACHE`, `$HF_HOME/hub`, `$XDG_CACHE_HOME/huggingface/hub`, then
/// `~/.cache/huggingface/hub` (the home directory comes
/// from `HOME`, or on Windows `USERPROFILE`, `HOME` or `HOMEDRIVE` + `HOMEPATH`). Returns `None`
/// when no home directory is known. The directory is not checked for existence.
pub fn resolve_hf_hub_cache_dir() -> Option<PathBuf> {
    resolve_hf_hub_cache_dir_with(|k| std::env::var(k).ok(), cfg!(windows))
}

pub(crate) fn resolve_hf_hub_cache_dir_with<F>(get_env: F, is_windows: bool) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    let non_empty = |key: &str| -> Option<String> {
        get_env(key).and_then(|v| {
            let trimmed = v.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        })
    };

    if let Some(hub_cache) =
        non_empty("HF_HUB_CACHE").or_else(|| non_empty("HUGGINGFACE_HUB_CACHE"))
    {
        return Some(PathBuf::from(hub_cache));
    }
    if let Some(hf_home) = non_empty("HF_HOME") {
        return Some(PathBuf::from(hf_home).join("hub"));
    }
    if let Some(xdg_cache) = non_empty("XDG_CACHE_HOME") {
        return Some(PathBuf::from(xdg_cache).join("huggingface").join("hub"));
    }

    let home_dir = if is_windows {
        non_empty("USERPROFILE")
            .map(PathBuf::from)
            .or_else(|| non_empty("HOME").map(PathBuf::from))
            .or_else(|| {
                let drive = non_empty("HOMEDRIVE")?;
                let path = non_empty("HOMEPATH")?;
                Some(PathBuf::from(format!("{drive}{path}")))
            })
    } else {
        non_empty("HOME").map(PathBuf::from)
    }?;

    Some(home_dir.join(".cache").join("huggingface").join("hub"))
}

pub(crate) fn hf_repo_dir_name(repo_id: &str) -> Option<String> {
    let mut s = repo_id.trim();
    for prefix in [
        "hf://",
        "https://huggingface.co/",
        "http://huggingface.co/",
        "huggingface.co/",
        "hf.co/",
    ] {
        if let Some(rest) = s.strip_prefix(prefix) {
            s = rest;
            break;
        }
    }
    let s = s.trim_matches('/');
    if s.is_empty() {
        return None;
    }
    let segments: Vec<&str> = s.split('/').collect();
    if !(1..=2).contains(&segments.len()) {
        return None;
    }
    for seg in &segments {
        if seg.is_empty()
            || *seg == "."
            || *seg == ".."
            || seg.contains('\\')
            || seg.contains('\0')
            || seg.contains(':')
            || seg.contains("--")
        {
            return None;
        }
    }
    Some(format!("models--{}", segments.join("--")))
}

pub(crate) fn hf_repo_id_from_dir_name(dir_name: &str) -> Option<String> {
    let rest = dir_name.strip_prefix("models--")?;
    if rest.is_empty() {
        return None;
    }
    let segments: Vec<&str> = rest.split("--").collect();
    if !(1..=2).contains(&segments.len()) {
        return None;
    }
    for seg in &segments {
        if seg.is_empty()
            || *seg == "."
            || *seg == ".."
            || seg.contains('/')
            || seg.contains('\\')
            || seg.contains('\0')
        {
            return None;
        }
    }
    Some(segments.join("/"))
}

fn is_safe_single_component(s: &str) -> bool {
    !s.is_empty()
        && s != "."
        && s != ".."
        && !s.contains('/')
        && !s.contains('\\')
        && !s.contains('\0')
}

fn validate_relative_subpath(rel: &str) -> Option<PathBuf> {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') {
        return None;
    }
    let mut out = PathBuf::new();
    let mut count = 0usize;
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(part) => {
                out.push(part);
                count += 1;
            }
            _ => return None,
        }
    }
    if count == 0 { None } else { Some(out) }
}

fn reasonable_ctx(v: &Value) -> Option<u64> {
    v.as_u64()
        .filter(|&n| (1..=MAX_CONTEXT_SENTINEL).contains(&n))
}

fn lookup_u64_with_text_cfg<'a>(
    root: &'a serde_json::Map<String, Value>,
    text_cfg: Option<&'a serde_json::Map<String, Value>>,
    keys: &[&str],
) -> Option<u64> {
    for key in keys {
        if let Some(v) = root.get(*key).and_then(Value::as_u64) {
            return Some(v);
        }
        if let Some(v) = text_cfg.and_then(|tc| tc.get(*key)).and_then(Value::as_u64) {
            return Some(v);
        }
    }
    None
}

fn lookup_ctx_with_text_cfg<'a>(
    root: &'a serde_json::Map<String, Value>,
    text_cfg: Option<&'a serde_json::Map<String, Value>>,
    keys: &[&str],
) -> Option<u64> {
    for key in keys {
        if let Some(v) = root.get(*key).and_then(reasonable_ctx) {
            return Some(v);
        }
        if let Some(v) = text_cfg
            .and_then(|tc| tc.get(*key))
            .and_then(reasonable_ctx)
        {
            return Some(v);
        }
    }
    None
}

fn lookup_str_with_text_cfg<'a>(
    root: &'a serde_json::Map<String, Value>,
    text_cfg: Option<&'a serde_json::Map<String, Value>>,
    keys: &[&str],
) -> Option<String> {
    for key in keys {
        if let Some(v) = root.get(*key).and_then(Value::as_str) {
            return Some(v.to_string());
        }
        if let Some(v) = text_cfg.and_then(|tc| tc.get(*key)).and_then(Value::as_str) {
            return Some(v.to_string());
        }
    }
    None
}

pub(crate) fn parse_hf_config_json(bytes: &[u8]) -> Result<HfModelConfig, LlmError> {
    let val: Value = serde_json::from_slice(bytes).map_err(|err| {
        LlmError::invalid_request(format!("invalid Hugging Face config.json: {err}"))
    })?;
    let root = val.as_object().ok_or_else(|| {
        LlmError::invalid_request("Hugging Face config.json root must be a JSON object")
    })?;
    let text_cfg = root.get("text_config").and_then(Value::as_object);

    let max_position_embeddings =
        lookup_ctx_with_text_cfg(root, text_cfg, &["max_position_embeddings"]);
    let context_window = max_position_embeddings.or_else(|| {
        lookup_ctx_with_text_cfg(
            root,
            text_cfg,
            &[
                "n_positions",
                "max_seq_len",
                "seq_length",
                "max_sequence_length",
                "n_ctx",
                "model_max_length",
            ],
        )
    });

    let architectures = root
        .get("architectures")
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    Ok(HfModelConfig {
        model_type: root
            .get("model_type")
            .and_then(Value::as_str)
            .map(str::to_string),
        architectures,
        max_position_embeddings,
        context_window,
        vocab_size: lookup_u64_with_text_cfg(root, text_cfg, &["vocab_size"]),
        hidden_size: lookup_u64_with_text_cfg(
            root,
            text_cfg,
            &["hidden_size", "n_embd", "d_model"],
        ),
        num_hidden_layers: lookup_u64_with_text_cfg(
            root,
            text_cfg,
            &["num_hidden_layers", "n_layer"],
        ),
        num_attention_heads: lookup_u64_with_text_cfg(
            root,
            text_cfg,
            &["num_attention_heads", "n_head"],
        ),
        num_key_value_heads: lookup_u64_with_text_cfg(root, text_cfg, &["num_key_value_heads"]),
        torch_dtype: lookup_str_with_text_cfg(root, text_cfg, &["torch_dtype", "dtype"]),
    })
}

pub(crate) fn read_hf_config(path: &Path) -> Result<HfModelConfig, LlmError> {
    let target = if path.is_dir() {
        path.join("config.json")
    } else {
        path.to_path_buf()
    };
    let meta = std::fs::metadata(&target).map_err(|err| {
        LlmError::invalid_request(format!(
            "failed inspecting HF config `{}`: {err}",
            target.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(LlmError::invalid_request(format!(
            "HF config path `{}` is not a regular file",
            target.display()
        )));
    }
    if meta.len() > MAX_CONFIG_JSON_BYTES {
        return Err(LlmError::invalid_request(format!(
            "HF config `{}` exceeds {} byte limit",
            target.display(),
            MAX_CONFIG_JSON_BYTES
        )));
    }
    let bytes = std::fs::read(&target).map_err(|err| {
        LlmError::invalid_request(format!(
            "failed reading HF config `{}`: {err}",
            target.display()
        ))
    })?;
    parse_hf_config_json(&bytes)
}

/// Whether `path` is a regular file that resolves inside the repository at `repo_dir`: a
/// symlink (or a path through one) must end in the repository's `blobs/`, and a regular file
/// must sit under its `snapshots/`.
fn is_repo_file(repo_dir: &Path, path: &Path) -> bool {
    if !std::fs::metadata(path).is_ok_and(|m| m.is_file()) {
        return false;
    }
    let Ok(resolved) = path.canonicalize() else {
        return false;
    };
    let inside = |dir: &str| {
        repo_dir
            .join(dir)
            .canonicalize()
            .is_ok_and(|root| resolved.starts_with(root))
    };
    if inside("blobs") {
        return true;
    }
    // Not a blob: only a real file under `snapshots/`, reached without any symlink.
    let Ok(snapshots) = repo_dir.join("snapshots").canonicalize() else {
        return false;
    };
    let unresolved = path
        .strip_prefix(repo_dir.join("snapshots"))
        .map(|rel| snapshots.join(rel));
    resolved.starts_with(&snapshots) && unresolved.is_ok_and(|p| p == resolved)
}

pub(crate) fn infer_gguf_quantization(filename: &str) -> Option<String> {
    let upper = filename.to_ascii_uppercase();
    let bytes = upper.as_bytes();
    let is_boundary = |b: u8| matches!(b, b'-' | b'_' | b'.' | b'/' | b' ');

    for tag in GGUF_QUANT_TAGS {
        let mut search_start = 0usize;
        while let Some(rel_idx) = upper[search_start..].find(tag) {
            let start = search_start + rel_idx;
            let end = start + tag.len();
            let left_ok = start == 0 || is_boundary(bytes[start - 1]);
            let right_ok = end == bytes.len() || is_boundary(bytes[end]);
            if left_ok && right_ok {
                return Some((*tag).to_string());
            }
            search_start = start + 1;
        }
    }
    None
}

/// A Hugging Face hub cache directory to look models up in.
///
/// Every lookup reads the file system afresh; nothing is cached in memory between calls.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfCache {
    hub_dir: PathBuf,
}

/// The hub directory's repositories, by lowercased directory name: each directory's name, its
/// repository ID and its path, sorted by repository ID.
#[derive(Default)]
struct RepoIndex {
    listed: bool,
    by_folded_name: HashMap<String, Vec<(String, String, PathBuf)>>,
}

impl HfCache {
    /// The cache at [`resolve_hf_hub_cache_dir`], or `None` when no home directory is known.
    pub fn from_env() -> Option<Self> {
        resolve_hf_hub_cache_dir().map(Self::new)
    }

    /// The cache rooted at `hub_dir` (the directory holding the `models--*` directories).
    pub fn new(hub_dir: impl Into<PathBuf>) -> Self {
        Self {
            hub_dir: hub_dir.into(),
        }
    }

    /// The hub cache directory.
    pub fn hub_dir(&self) -> &Path {
        &self.hub_dir
    }

    /// One listing of the hub directory, for any number of lookups.
    fn index_repos(&self) -> RepoIndex {
        let mut index = RepoIndex::default();
        let Ok(entries) = std::fs::read_dir(&self.hub_dir) else {
            return index;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_dir() {
                continue;
            }
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let Some(canonical) = hf_repo_id_from_dir_name(name_str) else {
                continue;
            };
            index
                .by_folded_name
                .entry(name_str.to_ascii_lowercase())
                .or_default()
                .push((name_str.to_string(), canonical, entry.path()));
        }
        for repos in index.by_folded_name.values_mut() {
            repos.sort_by(|a, b| a.1.cmp(&b.1));
        }
        index.listed = true;
        index
    }

    fn find_repo_dir(&self, repo_id: &str) -> Option<(String, PathBuf)> {
        self.find_repo_dir_in(&self.index_repos(), repo_id)
    }

    /// The repository directory for `repo_id`: the directory whose name matches exactly, else
    /// the first case-insensitive match by repository ID.
    fn find_repo_dir_in(&self, index: &RepoIndex, repo_id: &str) -> Option<(String, PathBuf)> {
        let mut candidates = Vec::new();
        if let Some(dir_name) = hf_repo_dir_name(repo_id) {
            candidates.push(dir_name);
        }
        if let Some((prefix, _)) = repo_id.rsplit_once(':')
            && let Some(dir_name) = hf_repo_dir_name(prefix)
            && !candidates.contains(&dir_name)
        {
            candidates.push(dir_name);
        }
        if candidates.is_empty() {
            return None;
        }

        if index.listed {
            let matches = |exact: bool| {
                candidates.iter().find_map(|cand| {
                    index
                        .by_folded_name
                        .get(&cand.to_ascii_lowercase())?
                        .iter()
                        .find(|(name, _, _)| !exact || name == cand)
                        .map(|(_, canonical, path)| (canonical.clone(), path.clone()))
                })
            };
            if let Some(found) = matches(true).or_else(|| matches(false)) {
                return Some(found);
            }
        }

        for dir_name in &candidates {
            let path = self.hub_dir.join(dir_name);
            if path.is_dir() {
                let canonical = hf_repo_id_from_dir_name(dir_name)?;
                return Some((canonical, path));
            }
        }
        None
    }

    fn collect_refs(repo_dir: &Path) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        let refs_dir = repo_dir.join("refs");
        if !refs_dir.is_dir() {
            return out;
        }
        Self::walk_refs_dir(&refs_dir, "", 0, &mut out);
        out
    }

    fn walk_refs_dir(dir: &Path, prefix: &str, depth: usize, out: &mut BTreeMap<String, String>) {
        if depth > 2 {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let ref_name = if prefix.is_empty() {
                name_str.to_string()
            } else {
                format!("{prefix}/{name_str}")
            };
            if ft.is_dir() {
                Self::walk_refs_dir(&entry.path(), &ref_name, depth + 1, out);
            } else if ft.is_file() {
                let path = entry.path();
                if let Ok(meta) = std::fs::metadata(&path)
                    && meta.len() > MAX_REF_FILE_BYTES
                {
                    continue;
                }
                if let Ok(raw) = std::fs::read_to_string(&path) {
                    let hash = raw.trim();
                    if is_safe_single_component(hash) {
                        out.insert(ref_name, hash.to_string());
                    }
                }
            }
        }
    }

    fn resolve_snapshot_in_repo(
        repo_dir: &Path,
        revision: Option<&str>,
    ) -> Option<(String, PathBuf, Vec<String>)> {
        let snapshots_dir = repo_dir.join("snapshots");
        if !snapshots_dir.is_dir() {
            return None;
        }
        let refs_map = Self::collect_refs(repo_dir);

        let (commit_hash, snapshot_dir) = if let Some(rev) = revision {
            let rev = rev.trim();
            if is_safe_single_component(rev) {
                let direct = snapshots_dir.join(rev);
                if direct.is_dir() {
                    (rev.to_string(), direct)
                } else {
                    let hash = refs_map.get(rev)?.clone();
                    let by_ref = snapshots_dir.join(&hash);
                    if !by_ref.is_dir() {
                        return None;
                    }
                    (hash, by_ref)
                }
            } else {
                let hash = refs_map.get(rev)?.clone();
                let by_ref = snapshots_dir.join(&hash);
                if !by_ref.is_dir() {
                    return None;
                }
                (hash, by_ref)
            }
        } else if let Some(hash) = refs_map
            .get("main")
            .or_else(|| refs_map.get("heads/main"))
            .filter(|h| snapshots_dir.join(h).is_dir())
        {
            (hash.clone(), snapshots_dir.join(hash))
        } else {
            let entries = std::fs::read_dir(&snapshots_dir).ok()?;
            let mut candidates: Vec<(SystemTime, String, PathBuf)> = Vec::new();
            for entry in entries.flatten() {
                let Ok(ft) = entry.file_type() else {
                    continue;
                };
                if !ft.is_dir() {
                    continue;
                }
                let name = entry.file_name();
                let Some(name_str) = name.to_str() else {
                    continue;
                };
                if !is_safe_single_component(name_str) {
                    continue;
                }
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(SystemTime::UNIX_EPOCH);
                candidates.push((mtime, name_str.to_string(), entry.path()));
            }
            candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let (_, hash, dir) = candidates.into_iter().next()?;
            (hash, dir)
        };

        let mut ref_names: Vec<String> = refs_map
            .iter()
            .filter(|&(_, hash)| hash == &commit_hash)
            .map(|(name, _)| name.clone())
            .collect();
        ref_names.sort();

        Some((commit_hash, snapshot_dir, ref_names))
    }

    fn collect_ggufs(repo_dir: &Path, snapshot_dir: &Path) -> Vec<HfGgufFile> {
        let mut out = Vec::new();
        Self::walk_gguf_dir(repo_dir, snapshot_dir, "", 0, &mut out);
        out.sort_by(|a, b| a.filename.cmp(&b.filename));
        out
    }

    fn walk_gguf_dir(
        repo_dir: &Path,
        dir: &Path,
        prefix: &str,
        depth: usize,
        out: &mut Vec<HfGgufFile>,
    ) {
        if depth > MAX_GGUF_WALK_DEPTH {
            return;
        }
        let Ok(entries) = std::fs::read_dir(dir) else {
            return;
        };
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            let rel = if prefix.is_empty() {
                name_str.to_string()
            } else {
                format!("{prefix}/{name_str}")
            };
            let path = entry.path();
            if ft.is_dir() {
                Self::walk_gguf_dir(repo_dir, &path, &rel, depth + 1, out);
            } else if ft.is_file() || ft.is_symlink() {
                let is_gguf = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"));
                if !is_gguf {
                    continue;
                }
                if !is_repo_file(repo_dir, &path) {
                    continue;
                }
                let Ok(meta) = std::fs::metadata(&path) else {
                    continue;
                };
                let quantization = infer_gguf_quantization(&rel);
                out.push(HfGgufFile {
                    filename: rel,
                    path,
                    size_bytes: Some(meta.len()),
                    quantization,
                });
            }
        }
    }

    fn inspect_snapshot(
        repo_id: String,
        revision: String,
        ref_names: Vec<String>,
        repo_dir: &Path,
        snapshot_dir: PathBuf,
    ) -> HfCachedModel {
        let repo_file = |name: &str| {
            let path = snapshot_dir.join(name);
            is_repo_file(repo_dir, &path).then_some(path)
        };
        let config_path = repo_file("config.json");
        let config = config_path
            .as_deref()
            .and_then(|path| read_hf_config(path).ok());
        let tokenizer_path = repo_file("tokenizer.json");
        let tokenizer_config_path = repo_file("tokenizer_config.json");

        let gguf_files = Self::collect_ggufs(repo_dir, &snapshot_dir);

        HfCachedModel {
            repo_id,
            revision,
            ref_names,
            snapshot_dir,
            config_path,
            config,
            tokenizer_path,
            tokenizer_config_path,
            gguf_files,
        }
    }

    /// The snapshot directory for `repo_id` at `revision`, or `None` when it is not cached.
    ///
    /// `repo_id` may be `org/name`, `name`, or carry an `hf://`, `hf.co/` or
    /// `https://huggingface.co/` prefix; a trailing `:tag` (as in Ollama-style names) is tried
    /// without the tag too. The directory name is matched exactly first, then
    /// case-insensitively. `revision` may be a commit hash or a ref name; without one, the
    /// snapshot `main` points at is used, else the most recently modified snapshot.
    pub fn resolve_snapshot_dir(&self, repo_id: &str, revision: Option<&str>) -> Option<PathBuf> {
        let (_, repo_dir) = self.find_repo_dir(repo_id)?;
        let (_, snapshot_dir, _) = Self::resolve_snapshot_in_repo(&repo_dir, revision)?;
        Some(snapshot_dir)
    }

    /// The cached model for `repo_id` at `revision`, resolved as in
    /// [`resolve_snapshot_dir`](Self::resolve_snapshot_dir), with its config, tokenizer and
    /// GGUF files inspected.
    pub fn resolve_model(&self, repo_id: &str, revision: Option<&str>) -> Option<HfCachedModel> {
        self.resolve_model_in(&self.index_repos(), repo_id, revision)
    }

    fn resolve_model_in(
        &self,
        index: &RepoIndex,
        repo_id: &str,
        revision: Option<&str>,
    ) -> Option<HfCachedModel> {
        let (canonical_repo_id, repo_dir) = self.find_repo_dir_in(index, repo_id)?;
        let (commit_hash, snapshot_dir, ref_names) =
            Self::resolve_snapshot_in_repo(&repo_dir, revision)?;
        Some(Self::inspect_snapshot(
            canonical_repo_id,
            commit_hash,
            ref_names,
            &repo_dir,
            snapshot_dir,
        ))
    }

    /// The path of `filename` (relative to the snapshot, `/`-separated) in the resolved
    /// snapshot, or `None` when it is missing, not a regular file, or resolves outside the
    /// repository (see the [module docs](self)).
    ///
    /// `filename` must be a plain relative path: `..`, `.`, absolute paths, backslashes and NUL
    /// bytes make the lookup return `None`.
    pub fn resolve_file(
        &self,
        repo_id: &str,
        filename: &str,
        revision: Option<&str>,
    ) -> Option<PathBuf> {
        let rel = validate_relative_subpath(filename)?;
        let (_, repo_dir) = self.find_repo_dir(repo_id)?;
        let (_, snapshot_dir, _) = Self::resolve_snapshot_in_repo(&repo_dir, revision)?;
        let candidate = snapshot_dir.join(rel);
        is_repo_file(&repo_dir, &candidate).then_some(candidate)
    }

    /// The path of the resolved snapshot's `tokenizer.json`.
    pub fn resolve_tokenizer(&self, repo_id: &str, revision: Option<&str>) -> Option<PathBuf> {
        self.resolve_file(repo_id, "tokenizer.json", revision)
    }

    /// The resolved snapshot's parsed `config.json`; `None` when it is missing, larger than
    /// 8 MiB or not valid JSON.
    pub fn resolve_config(&self, repo_id: &str, revision: Option<&str>) -> Option<HfModelConfig> {
        let path = self.resolve_file(repo_id, "config.json", revision)?;
        read_hf_config(&path).ok()
    }

    /// The resolved snapshot's context window in tokens, from its `config.json`.
    pub fn resolve_context_window(&self, repo_id: &str, revision: Option<&str>) -> Option<u64> {
        let cfg = self.resolve_config(repo_id, revision)?;
        cfg.context_window.or(cfg.max_position_embeddings)
    }

    /// Every snapshot of every model repository in the cache, sorted by repository ID and
    /// then revision.
    ///
    /// Returns an empty list when the cache directory does not exist. Entries that are not
    /// model repositories or have unreadable snapshots are skipped.
    ///
    /// # Errors
    ///
    /// `LlmError::InvalidRequest` when the cache directory exists but cannot be read.
    pub fn discover_models(&self) -> Result<Vec<HfCachedModel>, LlmError> {
        if !self.hub_dir.exists() {
            return Ok(Vec::new());
        }
        let entries = std::fs::read_dir(&self.hub_dir).map_err(|err| {
            LlmError::invalid_request(format!(
                "failed reading HF hub cache directory `{}`: {err}",
                self.hub_dir.display()
            ))
        })?;

        let mut models = Vec::new();
        for entry in entries.flatten() {
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if !ft.is_dir() {
                continue;
            }
            let dir_name = entry.file_name();
            let Some(dir_name_str) = dir_name.to_str() else {
                continue;
            };
            let Some(repo_id) = hf_repo_id_from_dir_name(dir_name_str) else {
                continue;
            };
            let repo_dir = entry.path();
            let refs_map = Self::collect_refs(&repo_dir);
            let snapshots_dir = repo_dir.join("snapshots");
            let Ok(snap_entries) = std::fs::read_dir(&snapshots_dir) else {
                continue;
            };

            let mut ref_by_hash: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
            for (rname, hash) in &refs_map {
                ref_by_hash
                    .entry(hash.clone())
                    .or_default()
                    .insert(rname.clone());
            }

            let mut snap_dirs = Vec::new();
            for snap in snap_entries.flatten() {
                let Ok(sft) = snap.file_type() else {
                    continue;
                };
                if !sft.is_dir() {
                    continue;
                }
                let sname = snap.file_name();
                let Some(sname_str) = sname.to_str() else {
                    continue;
                };
                if !is_safe_single_component(sname_str) {
                    continue;
                }
                snap_dirs.push((sname_str.to_string(), snap.path()));
            }
            snap_dirs.sort_by(|a, b| a.0.cmp(&b.0));

            for (revision, snapshot_dir) in snap_dirs {
                let ref_names = ref_by_hash
                    .remove(&revision)
                    .map(|set| set.into_iter().collect())
                    .unwrap_or_default();
                models.push(Self::inspect_snapshot(
                    repo_id.clone(),
                    revision,
                    ref_names,
                    &repo_dir,
                    snapshot_dir,
                ));
            }
        }

        models.sort_by(|a, b| {
            a.repo_id
                .cmp(&b.repo_id)
                .then_with(|| a.revision.cmp(&b.revision))
        });
        Ok(models)
    }

    /// Every GGUF file in every cached snapshot, in the order of
    /// [`discover_models`](Self::discover_models).
    ///
    /// # Errors
    ///
    /// As for [`discover_models`](Self::discover_models).
    pub fn discover_ggufs(&self) -> Result<Vec<HfCachedGguf>, LlmError> {
        let models = self.discover_models()?;
        let mut ggufs = Vec::new();
        for model in models {
            for file in model.gguf_files {
                ggufs.push(HfCachedGguf {
                    repo_id: model.repo_id.clone(),
                    revision: model.revision.clone(),
                    file,
                });
            }
        }
        Ok(ggufs)
    }

    /// Fills in missing context windows and quantizations of local runtime models from the
    /// cache, looking each instance up by its ID (see
    /// [`resolve_snapshot_dir`](Self::resolve_snapshot_dir)). Values already set are kept.
    /// The hub directory is listed once for all instances.
    pub fn enrich_local_instances(&self, instances: &mut [LocalModelInstance]) {
        let mut index = None;
        for inst in instances {
            if inst.active_context_window.is_some() && inst.quantization.is_some() {
                continue;
            }
            let index = index.get_or_insert_with(|| self.index_repos());
            if let Some(model) = self.resolve_model_in(index, &inst.id, None) {
                if inst.active_context_window.is_none() {
                    inst.active_context_window = model.context_window();
                }
                if inst.quantization.is_none() {
                    inst.quantization = model
                        .gguf_files
                        .first()
                        .and_then(|g| g.quantization.clone());
                }
            }
        }
    }
}
