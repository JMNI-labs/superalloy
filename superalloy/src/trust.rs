//! Offline `publisher.json` trust store management, passphrase-encrypted Ed25519
//! private key PEM storage (`scrypt` + `AES-256-GCM`, plus OpenSSL PBES2 PKCS#8 decryption),
//! and key parsing.

use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use aes_gcm::aead::{Aead, KeyInit, Payload};
use aes_gcm::{Aes256Gcm, Nonce};
use base64::Engine;
use ed25519_dalek::{SigningKey, VerifyingKey};
use superalloy_ingot::{parse_trust_file, PublisherProfile, PublisherTrustFile, PublisherTrustStore};
use zeroize::Zeroizing;

use crate::error::SuperalloyError;

/// Minimum UTF-8 byte length required for key encryption passphrases.
pub const MIN_PASSPHRASE_BYTES: usize = 16;

/// Default `scrypt` work factor (`N = 2^15 = 32768`, `r = 8`, `p = 1`).
pub const DEFAULT_SCRYPT_LOG_N: u8 = 15;
pub const DEFAULT_SCRYPT_R: u32 = 8;
pub const DEFAULT_SCRYPT_P: u32 = 1;

const ENC_MAGIC: &[u8; 12] = b"SA-ENCKEY-V1";
const ENC_HEADER_LEN: usize = 12 + 1 + 4 + 4 + 32 + 12; // 65 bytes
const MIN_SCRYPT_LOG_N: u8 = 10;
const MAX_SCRYPT_LOG_N: u8 = 20;
const MAX_SCRYPT_R: u32 = 32;
const MAX_SCRYPT_P: u32 = 16;
const MAX_PBKDF2_ITERATIONS: u32 = 10_000_000;

const ED25519_OID: pkcs8::ObjectIdentifier = pkcs8::ObjectIdentifier::new_unwrap("1.3.101.112");

const PKCS8_ED25519_PREFIX: [u8; 16] = [
    0x30, 0x2e, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x04, 0x22, 0x04, 0x20,
];

/// Default trust store location (`$HOME/.superalloy/publisher.json`).
pub fn default_trust_path() -> PathBuf {
    default_state_root().join("publisher.json")
}

/// Default `.verified` model cache root (`$HOME/.superalloy/cache`).
pub fn default_cache_dir() -> PathBuf {
    default_state_root().join("cache")
}

fn default_state_root() -> PathBuf {
    // Standard Unix home directory lookup (not a behavior toggle).
    if let Some(home) = std::env::var_os("HOME") {
        PathBuf::from(home).join(".superalloy")
    } else {
        PathBuf::from(".superalloy")
    }
}

/// Create `dir` (and missing ancestors) with POSIX `0700` permissions when it does not exist.
/// If `dir` already exists and is the default `~/.superalloy` state root, tighten it to `0700`.
pub fn ensure_private_dir(dir: &Path) -> Result<(), SuperalloyError> {
    if dir.as_os_str().is_empty() {
        return Ok(());
    }
    let existed = dir.exists();
    if !existed {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = fs::DirBuilder::new();
            builder.recursive(true).mode(0o700);
            builder.create(dir)?;
        }
        #[cfg(not(unix))]
        {
            fs::create_dir_all(dir)?;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
        }
    } else if dir == default_state_root() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
        }
    }
    Ok(())
}

/// Enforce POSIX `0600` permissions on a sensitive file (private key or `publisher.json`).
pub fn set_private_file_perms(path: &Path) -> Result<(), SuperalloyError> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    let _ = path;
    Ok(())
}

fn open_private_temp_file(path: &Path) -> Result<File, SuperalloyError> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    Ok(opts.open(path)?)
}

fn atomic_write_private_file(path: &Path, data: &[u8]) -> Result<(), SuperalloyError> {
    if let Some(parent) = path.parent() {
        ensure_private_dir(parent)?;
    }
    let parent_dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let mut nonce = [0u8; 8];
    getrandom::getrandom(&mut nonce)
        .map_err(|e| SuperalloyError::SigningKey(format!("CSPRNG failed: {e}")))?;
    let tmp = parent_dir.join(format!(
        ".{fname}.tmp.{}.{}",
        std::process::id(),
        hex::encode(nonce)
    ));
    let write_res = (|| -> Result<(), SuperalloyError> {
        let mut f = open_private_temp_file(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
        drop(f);
        set_private_file_perms(&tmp)?;
        fs::rename(&tmp, path)?;
        #[cfg(unix)]
        {
            fs::File::open(parent_dir)?.sync_all()?;
        }
        Ok(())
    })();
    if write_res.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    write_res
}

/// Manages a `publisher.json` trust store file on disk (supports both array and object forms).
#[derive(Debug, Clone)]
pub struct TrustManager {
    path: PathBuf,
}

impl TrustManager {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn load_file(&self) -> Result<PublisherTrustFile, SuperalloyError> {
        if !self.path.is_file() {
            return Ok(PublisherTrustFile::default());
        }
        let bytes = fs::read(&self.path)?;
        Ok(parse_trust_file(&bytes)?)
    }

    pub fn save_file(&self, file: &PublisherTrustFile) -> Result<(), SuperalloyError> {
        let json_bytes = serde_json::to_vec_pretty(file)?;
        atomic_write_private_file(&self.path, &json_bytes)
    }

    pub fn load_store(&self) -> Result<PublisherTrustStore, SuperalloyError> {
        if !self.path.is_file() {
            return Ok(PublisherTrustStore::new());
        }
        let bytes = fs::read(&self.path)?;
        Ok(PublisherTrustStore::from_json_slice(&bytes)?)
    }

    pub fn list_publishers(&self) -> Result<PublisherTrustFile, SuperalloyError> {
        self.load_file()
    }

    /// Add or validate a trusted publisher profile in `publisher.json`.
    pub fn add_publisher(&self, profile: PublisherProfile) -> Result<String, SuperalloyError> {
        let vk = profile.verifying_key()?;
        let fp = hex::encode(superalloy_ingot::key_fingerprint(&vk));

        let mut doc = self.load_file()?;
        // Validate against existing trust store rules (rejects conflicting namespace/name/dev flags).
        let mut store = self.load_store()?;
        store.add_profile(profile.clone())?;

        if !doc
            .publishers
            .iter()
            .any(|p| p.public_key == profile.public_key)
        {
            doc.publishers.push(profile);
        }
        self.save_file(&doc)?;
        Ok(fp)
    }

    /// Permanently revoke a 32-byte SHA-256 key fingerprint (64 hex chars).
    pub fn revoke_fingerprint(&self, fingerprint_hex: &str) -> Result<(), SuperalloyError> {
        let decoded = hex::decode(fingerprint_hex).map_err(|e| {
            SuperalloyError::Trust(format!("invalid fingerprint hex `{fingerprint_hex}`: {e}"))
        })?;
        if decoded.len() != 32 {
            return Err(SuperalloyError::Trust(format!(
                "fingerprint must be 32 bytes (64 hex chars), got {} bytes",
                decoded.len()
            )));
        }
        let norm = hex::encode(&decoded);
        let mut doc = self.load_file()?;
        if !doc.revoked_fingerprints.iter().any(|x| x.eq_ignore_ascii_case(&norm)) {
            doc.revoked_fingerprints.push(norm);
        }
        self.save_file(&doc)?;
        Ok(())
    }
}

/// Validate that a key encryption passphrase meets the minimum UTF-8 byte requirement.
pub fn validate_passphrase(passphrase: &str) -> Result<(), SuperalloyError> {
    if passphrase.len() < MIN_PASSPHRASE_BYTES {
        return Err(SuperalloyError::SigningKey(format!(
            "passphrase must be at least {MIN_PASSPHRASE_BYTES} UTF-8 bytes (got {})",
            passphrase.len()
        )));
    }
    Ok(())
}

/// Generate a fresh Ed25519 signing key from the OS CSPRNG.
pub fn generate_signing_key() -> Result<SigningKey, SuperalloyError> {
    let mut seed = Zeroizing::new([0u8; 32]);
    getrandom::getrandom(seed.as_mut())
        .map_err(|e| SuperalloyError::SigningKey(format!("OS CSPRNG failed: {e}")))?;
    Ok(SigningKey::from_bytes(&seed))
}

/// Returns `true` if `input` contains an encrypted private key PEM envelope.
pub fn is_encrypted_signing_key_pem(input: &str) -> bool {
    input.contains("BEGIN ENCRYPTED PRIVATE KEY")
}

/// Returns `true` if the file at `path` contains an encrypted private key PEM envelope.
pub fn is_encrypted_signing_key_file(path: impl AsRef<Path>) -> Result<bool, SuperalloyError> {
    let raw = fs::read_to_string(path.as_ref())?;
    Ok(is_encrypted_signing_key_pem(&raw))
}

/// Encode an Ed25519 [`SigningKey`] into a passphrase-encrypted PEM envelope
/// (`-----BEGIN ENCRYPTED PRIVATE KEY-----`) using `scrypt` (`N=2^15, r=8, p=1`) + `AES-256-GCM`
/// with header parameters authenticated as AAD.
pub fn encode_encrypted_signing_key_pem(
    key: &SigningKey,
    passphrase: &str,
) -> Result<String, SuperalloyError> {
    encode_encrypted_signing_key_pem_with_params(
        key,
        passphrase,
        DEFAULT_SCRYPT_LOG_N,
        DEFAULT_SCRYPT_R,
        DEFAULT_SCRYPT_P,
    )
}

/// Encode an Ed25519 [`SigningKey`] with explicit validated `scrypt` parameters.
pub fn encode_encrypted_signing_key_pem_with_params(
    key: &SigningKey,
    passphrase: &str,
    log_n: u8,
    r: u32,
    p: u32,
) -> Result<String, SuperalloyError> {
    validate_passphrase(passphrase)?;
    if !(MIN_SCRYPT_LOG_N..=MAX_SCRYPT_LOG_N).contains(&log_n)
        || !(1..=MAX_SCRYPT_R).contains(&r)
        || !(1..=MAX_SCRYPT_P).contains(&p)
    {
        return Err(SuperalloyError::SigningKey(format!(
            "invalid scrypt parameters (log_n={log_n}, r={r}, p={p})"
        )));
    }
    let params = scrypt::Params::new(log_n, r, p, 32)
        .map_err(|e| SuperalloyError::SigningKey(format!("invalid scrypt params: {e}")))?;

    let mut salt = [0u8; 32];
    let mut nonce_bytes = [0u8; 12];
    getrandom::getrandom(&mut salt)
        .map_err(|e| SuperalloyError::SigningKey(format!("OS CSPRNG failed: {e}")))?;
    getrandom::getrandom(&mut nonce_bytes)
        .map_err(|e| SuperalloyError::SigningKey(format!("OS CSPRNG failed: {e}")))?;

    let mut derived = Zeroizing::new([0u8; 32]);
    scrypt::scrypt(passphrase.as_bytes(), &salt, &params, derived.as_mut())
        .map_err(|e| SuperalloyError::SigningKey(format!("scrypt key derivation failed: {e}")))?;

    let mut header = [0u8; ENC_HEADER_LEN];
    header[0..12].copy_from_slice(ENC_MAGIC);
    header[12] = log_n;
    header[13..17].copy_from_slice(&r.to_le_bytes());
    header[17..21].copy_from_slice(&p.to_le_bytes());
    header[21..53].copy_from_slice(&salt);
    header[53..65].copy_from_slice(&nonce_bytes);

    let mut pkcs8_der = Zeroizing::new(Vec::with_capacity(48));
    pkcs8_der.extend_from_slice(&PKCS8_ED25519_PREFIX);
    pkcs8_der.extend_from_slice(key.as_bytes());

    let cipher = Aes256Gcm::new_from_slice(derived.as_ref())
        .map_err(|e| SuperalloyError::SigningKey(format!("AES-256-GCM init failed: {e}")))?;
    let ciphertext = cipher
        .encrypt(
            Nonce::from_slice(&nonce_bytes),
            Payload {
                msg: pkcs8_der.as_slice(),
                aad: &header,
            },
        )
        .map_err(|e| SuperalloyError::SigningKey(format!("key encryption failed: {e}")))?;

    let mut envelope = Vec::with_capacity(ENC_HEADER_LEN + ciphertext.len());
    envelope.extend_from_slice(&header);
    envelope.extend_from_slice(&ciphertext);

    let b64 = base64::engine::general_purpose::STANDARD.encode(&envelope);
    let mut pem = String::from("-----BEGIN ENCRYPTED PRIVATE KEY-----\n");
    for chunk in b64.as_bytes().chunks(64) {
        pem.push_str(std::str::from_utf8(chunk).expect("base64 is valid ASCII"));
        pem.push('\n');
    }
    pem.push_str("-----END ENCRYPTED PRIVATE KEY-----\n");
    Ok(pem)
}

/// Parse and decrypt a passphrase-encrypted Ed25519 PEM envelope — supporting both
/// superalloy's native `scrypt` + `AES-256-GCM` envelope and standard RFC 5958 OpenSSL PBES2
/// ASN.1 encrypted PKCS#8 (`PBKDF2-HMAC-SHA256/SHA512` or `scrypt` + `AES-128/192/256-CBC`).
pub fn parse_encrypted_signing_key_pem(
    input: &str,
    passphrase: &str,
) -> Result<SigningKey, SuperalloyError> {
    if passphrase.is_empty() {
        return Err(SuperalloyError::SigningKey(
            "passphrase is required to decrypt encrypted private key".to_string(),
        ));
    }
    let trimmed = input.trim();
    if !trimmed.contains("BEGIN ENCRYPTED PRIVATE KEY")
        || !trimmed.contains("END ENCRYPTED PRIVATE KEY")
    {
        return Err(SuperalloyError::SigningKey(
            "malformed encrypted private key PEM markers".to_string(),
        ));
    }
    let b64: String = trimmed
        .lines()
        .filter(|l| !l.trim().starts_with("-----"))
        .map(str::trim)
        .collect();
    let envelope = base64::engine::general_purpose::STANDARD
        .decode(&b64)
        .map_err(|e| SuperalloyError::SigningKey(format!("invalid encrypted PEM base64: {e}")))?;
    if envelope.first() == Some(&0x30) {
        return parse_pkcs8_pbes2_signing_key_der(&envelope, passphrase);
    }
    if envelope.len() < ENC_HEADER_LEN + 48 + 16 {
        return Err(SuperalloyError::SigningKey(format!(
            "encrypted private key envelope too short ({} bytes)",
            envelope.len()
        )));
    }
    let header = &envelope[..ENC_HEADER_LEN];
    if &header[0..12] != ENC_MAGIC {
        return Err(SuperalloyError::SigningKey(
            "unsupported encrypted private key envelope format".to_string(),
        ));
    }
    let log_n = header[12];
    let r = u32::from_le_bytes(header[13..17].try_into().unwrap());
    let p = u32::from_le_bytes(header[17..21].try_into().unwrap());
    if !(MIN_SCRYPT_LOG_N..=MAX_SCRYPT_LOG_N).contains(&log_n)
        || !(1..=MAX_SCRYPT_R).contains(&r)
        || !(1..=MAX_SCRYPT_P).contains(&p)
    {
        return Err(SuperalloyError::SigningKey(format!(
            "encrypted key scrypt parameters out of safe bounds (log_n={log_n}, r={r}, p={p})"
        )));
    }
    let salt = &header[21..53];
    let nonce_bytes = &header[53..65];
    let ciphertext = &envelope[ENC_HEADER_LEN..];

    let params = scrypt::Params::new(log_n, r, p, 32)
        .map_err(|e| SuperalloyError::SigningKey(format!("invalid scrypt params: {e}")))?;
    let mut derived = Zeroizing::new([0u8; 32]);
    scrypt::scrypt(passphrase.as_bytes(), salt, &params, derived.as_mut())
        .map_err(|e| SuperalloyError::SigningKey(format!("scrypt key derivation failed: {e}")))?;

    let cipher = Aes256Gcm::new_from_slice(derived.as_ref())
        .map_err(|e| SuperalloyError::SigningKey(format!("AES-256-GCM init failed: {e}")))?;
    let plaintext = Zeroizing::new(
        cipher
            .decrypt(
                Nonce::from_slice(nonce_bytes),
                Payload {
                    msg: ciphertext,
                    aad: header,
                },
            )
            .map_err(|_| {
                SuperalloyError::SigningKey(
                    "failed to decrypt signing key (wrong passphrase or tampered key file)"
                        .to_string(),
                )
            })?,
    );
    if plaintext.len() != 48 || plaintext[..16] != PKCS8_ED25519_PREFIX {
        return Err(SuperalloyError::SigningKey(
            "decrypted payload is not a valid RFC 8410 Ed25519 PKCS#8 key".to_string(),
        ));
    }
    let mut seed = Zeroizing::new([0u8; 32]);
    seed.copy_from_slice(&plaintext[16..48]);
    Ok(SigningKey::from_bytes(&seed))
}

fn parse_pkcs8_pbes2_signing_key_der(
    der: &[u8],
    passphrase: &str,
) -> Result<SigningKey, SuperalloyError> {
    use pkcs8::pkcs5::{
        pbes2::{Kdf, Pbkdf2Prf},
        EncryptionScheme,
    };

    let encrypted = pkcs8::EncryptedPrivateKeyInfo::try_from(der).map_err(|e| match e {
        pkcs8::Error::Asn1(der_err) => match der_err.kind() {
            pkcs8::der::ErrorKind::OidUnknown { oid } => SuperalloyError::SigningKey(format!(
                "unsupported OpenSSL PKCS#8 encryption algorithm OID {oid}; use PBES2 (PBKDF2-HMAC-SHA256/SHA512 or scrypt + AES-128/192/256-CBC) or re-encode with `superalloy key-password`"
            )),
            _ => SuperalloyError::SigningKey(
                "invalid or unsupported OpenSSL encrypted PKCS#8 DER key (expected PBES2 with PBKDF2-SHA256/SHA512 or scrypt and AES-128/192/256-CBC)"
                    .to_string(),
            ),
        },
        _ => SuperalloyError::SigningKey(
            "invalid or unsupported OpenSSL encrypted PKCS#8 DER key".to_string(),
        ),
    })?;

    match &encrypted.encryption_algorithm {
        EncryptionScheme::Pbes1(alg) => {
            return Err(SuperalloyError::SigningKey(format!(
                "legacy PKCS#5 PBES1 encryption (OID {}) is unsupported; re-encode the key with PBES2 or `superalloy key-password`",
                alg.oid()
            )));
        }
        EncryptionScheme::Pbes2(params) => match &params.kdf {
            Kdf::Pbkdf2(pp) => {
                if pp.iteration_count == 0 || pp.iteration_count > MAX_PBKDF2_ITERATIONS {
                    return Err(SuperalloyError::SigningKey(format!(
                        "OpenSSL PBES2 PBKDF2 iteration count {} out of safe bounds (1..={MAX_PBKDF2_ITERATIONS})",
                        pp.iteration_count
                    )));
                }
                if pp.prf == Pbkdf2Prf::HmacWithSha1 {
                    return Err(SuperalloyError::SigningKey(
                        "legacy OpenSSL PBES2 PBKDF2-HMAC-SHA1 PRF is unsupported; re-encrypt the key with PBKDF2-HMAC-SHA256/SHA512 or scrypt"
                            .to_string(),
                    ));
                }
            }
            Kdf::Scrypt(sp) => {
                if sp.cost_parameter == 0 || !sp.cost_parameter.is_power_of_two() {
                    return Err(SuperalloyError::SigningKey(format!(
                        "invalid OpenSSL PBES2 scrypt cost parameter N={} (must be a power of two)",
                        sp.cost_parameter
                    )));
                }
                let log_n = sp.cost_parameter.trailing_zeros() as u8;
                let r = u32::from(sp.block_size);
                let p = u32::from(sp.parallelization);
                if !(1..=MAX_SCRYPT_LOG_N).contains(&log_n)
                    || !(1..=MAX_SCRYPT_R).contains(&r)
                    || !(1..=MAX_SCRYPT_P).contains(&p)
                {
                    return Err(SuperalloyError::SigningKey(format!(
                        "OpenSSL PBES2 scrypt parameters out of safe bounds (log_n={log_n}, r={r}, p={p})"
                    )));
                }
            }
            _ => {
                return Err(SuperalloyError::SigningKey(
                    "unsupported OpenSSL PBES2 key derivation function".to_string(),
                ));
            }
        },
        _ => {
            return Err(SuperalloyError::SigningKey(
                "unsupported OpenSSL PKCS#8 encryption scheme".to_string(),
            ));
        }
    }

    if encrypted.encrypted_data.is_empty() {
        return Err(SuperalloyError::SigningKey(
            "encrypted OpenSSL PKCS#8 key payload is empty".to_string(),
        ));
    }

    let mut plaintext_buf = Zeroizing::new(encrypted.encrypted_data.to_vec());
    let plaintext_len = encrypted
        .encryption_algorithm
        .decrypt_in_place(passphrase.as_bytes(), plaintext_buf.as_mut_slice())
        .map_err(|e| match e {
            pkcs8::pkcs5::Error::DecryptFailed | pkcs8::pkcs5::Error::EncryptFailed => {
                SuperalloyError::SigningKey(
                    "failed to decrypt OpenSSL PBES2 signing key (wrong passphrase or corrupted key file)"
                        .to_string(),
                )
            }
            pkcs8::pkcs5::Error::NoPbes1CryptSupport => SuperalloyError::SigningKey(
                "legacy PKCS#5 PBES1 encryption is unsupported; re-encode the key with PBES2 or `superalloy key-password`"
                    .to_string(),
            ),
            pkcs8::pkcs5::Error::UnsupportedAlgorithm { oid } => SuperalloyError::SigningKey(
                format!(
                    "unsupported OpenSSL PBES2 algorithm OID {oid}; use PBKDF2-HMAC-SHA256/SHA512 or scrypt with AES-128/192/256-CBC"
                ),
            ),
            pkcs8::pkcs5::Error::AlgorithmParametersInvalid { oid } => {
                SuperalloyError::SigningKey(format!(
                    "invalid OpenSSL PBES2 parameters for algorithm OID {oid}"
                ))
            }
            _ => SuperalloyError::SigningKey(
                "failed to decrypt OpenSSL PBES2 signing key".to_string(),
            ),
        })?
        .len();
    let plaintext = &plaintext_buf[..plaintext_len];

    let pki = pkcs8::PrivateKeyInfo::try_from(plaintext).map_err(|_| {
        SuperalloyError::SigningKey(
            "failed to decrypt OpenSSL PBES2 signing key (wrong passphrase or corrupted key file)"
                .to_string(),
        )
    })?;
    if pki.algorithm.oid != ED25519_OID {
        return Err(SuperalloyError::SigningKey(format!(
            "decrypted PKCS#8 key is not an Ed25519 key (algorithm OID {}, expected {ED25519_OID})",
            pki.algorithm.oid
        )));
    }
    if pki.algorithm.parameters.is_some() {
        return Err(SuperalloyError::SigningKey(
            "decrypted Ed25519 PKCS#8 key must not include algorithm parameters".to_string(),
        ));
    }
    if pki.private_key.len() != 34 || pki.private_key[0] != 0x04 || pki.private_key[1] != 0x20 {
        return Err(SuperalloyError::SigningKey(
            "decrypted Ed25519 PKCS#8 private key payload is malformed".to_string(),
        ));
    }
    let mut seed = Zeroizing::new([0u8; 32]);
    seed.copy_from_slice(&pki.private_key[2..34]);
    let signing_key = SigningKey::from_bytes(&seed);
    if let Some(embedded_pub) = pki.public_key {
        if embedded_pub != signing_key.verifying_key().as_bytes() {
            return Err(SuperalloyError::SigningKey(
                "decrypted PKCS#8 v2 Ed25519 embedded public key does not match private seed"
                    .to_string(),
            ));
        }
    }
    Ok(signing_key)
}

/// Atomically save an Ed25519 signing key as a passphrase-encrypted PEM file with
/// `0700` on newly created parent directories and `0600` on the key file.
pub fn save_encrypted_signing_key_file(
    path: impl AsRef<Path>,
    key: &SigningKey,
    passphrase: &str,
) -> Result<(), SuperalloyError> {
    let pem = Zeroizing::new(encode_encrypted_signing_key_pem(key, passphrase)?);
    atomic_write_private_file(path.as_ref(), pem.as_bytes())
}

/// Read a passphrase from a file, stripping only a single trailing `\n` or `\r\n`.
pub fn read_passphrase_from_file(path: impl AsRef<Path>) -> Result<Zeroizing<String>, SuperalloyError> {
    let mut raw = Zeroizing::new(fs::read_to_string(path.as_ref())?);
    if raw.ends_with('\n') {
        raw.pop();
        if raw.ends_with('\r') {
            raw.pop();
        }
    }
    Ok(raw)
}

/// Read a passphrase from stdin without echoing when attached to a POSIX TTY,
/// or read a single line from piped stdin for non-interactive automation.
pub fn read_passphrase_interactive(prompt: &str) -> Result<Zeroizing<String>, SuperalloyError> {
    use std::io::IsTerminal;

    let stdin = std::io::stdin();
    let is_tty = stdin.is_terminal();
    if is_tty {
        eprint!("{prompt}");
        let _ = std::io::stderr().flush();
    }

    #[cfg(unix)]
    struct EchoGuard {
        fd: libc::c_int,
        orig: libc::termios,
        active: bool,
    }
    #[cfg(unix)]
    impl Drop for EchoGuard {
        fn drop(&mut self) {
            if self.active {
                // SAFETY: fd is stdin and orig was populated by tcgetattr.
                unsafe {
                    let _ = libc::tcsetattr(self.fd, libc::TCSANOW, &self.orig);
                }
            }
        }
    }

    #[cfg(unix)]
    let _guard = if is_tty {
        use std::os::fd::AsRawFd;
        let fd = stdin.as_raw_fd();
        let mut term: libc::termios = unsafe { std::mem::zeroed() };
        if unsafe { libc::tcgetattr(fd, &mut term) } != 0 {
            return Err(SuperalloyError::SigningKey(
                "failed to query terminal attributes for passphrase prompt".to_string(),
            ));
        }
        let orig = term;
        term.c_lflag &= !libc::ECHO;
        if unsafe { libc::tcsetattr(fd, libc::TCSANOW, &term) } != 0 {
            return Err(SuperalloyError::SigningKey(
                "failed to disable terminal echo for passphrase prompt".to_string(),
            ));
        }
        Some(EchoGuard {
            fd,
            orig,
            active: true,
        })
    } else {
        None
    };

    let mut line = Zeroizing::new(String::new());
    stdin.lock().read_line(&mut line)?;
    if is_tty {
        eprintln!();
    }
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
    Ok(line)
}

/// Build a ready-to-paste `publisher.json` array entry.
pub fn publisher_json_entry(
    name: &str,
    namespace: &str,
    verifying_key: &VerifyingKey,
    development: bool,
) -> serde_json::Value {
    serde_json::json!([
        {
            "name": name,
            "namespace": namespace,
            "public_key": verifying_key.to_bytes().to_vec(),
            "development": development,
        }
    ])
}

/// Load an Ed25519 private signing key from disk, handling superalloy's native encrypted PEM,
/// standard OpenSSL PBES2 encrypted PKCS#8 PEM (`-----BEGIN ENCRYPTED PRIVATE KEY-----`),
/// and legacy plaintext dev keys.
///
/// Returns `(signing_key, is_legacy_plaintext)`.
pub fn load_signing_key_with_passphrase(
    path: impl AsRef<Path>,
    passphrase: Option<&str>,
) -> Result<(SigningKey, bool), SuperalloyError> {
    let raw = Zeroizing::new(fs::read_to_string(path.as_ref())?);
    if is_encrypted_signing_key_pem(&raw) {
        let pass = passphrase.ok_or_else(|| {
            SuperalloyError::SigningKey(
                "signing key is encrypted; supply a passphrase via --passphrase-file or interactive prompt"
                    .to_string(),
            )
        })?;
        let key = parse_encrypted_signing_key_pem(&raw, pass)?;
        return Ok((key, false));
    }
    if passphrase.is_some() {
        return Err(SuperalloyError::SigningKey(
            "signing key file is unencrypted legacy plaintext, but a passphrase was supplied; remove --passphrase-file or encrypt the key with `superalloy key-password`"
                .to_string(),
        ));
    }
    let key = parse_signing_key_str(&raw)?;
    Ok((key, true))
}

/// Parse an Ed25519 private signing key from either:
/// - Legacy plaintext PKCS#8 PEM (`-----BEGIN PRIVATE KEY-----`), or
/// - 64-character hex string (raw 32-byte Ed25519 secret seed).
///
/// Encrypted keys must be loaded via [`load_signing_key_with_passphrase`].
pub fn load_signing_key(path: impl AsRef<Path>) -> Result<SigningKey, SuperalloyError> {
    let (key, _legacy) = load_signing_key_with_passphrase(path, None)?;
    Ok(key)
}

pub fn parse_signing_key_str(input: &str) -> Result<SigningKey, SuperalloyError> {
    let trimmed = input.trim();
    if is_encrypted_signing_key_pem(trimmed) {
        return Err(SuperalloyError::SigningKey(
            "signing key is encrypted; use parse_encrypted_signing_key_pem with a passphrase"
                .to_string(),
        ));
    }
    if trimmed.contains("BEGIN PRIVATE KEY") {
        let b64: String = trimmed
            .lines()
            .filter(|l| !l.trim().starts_with("-----"))
            .map(str::trim)
            .collect();
        let der = Zeroizing::new(
            base64::engine::general_purpose::STANDARD
                .decode(&b64)
                .map_err(|e| SuperalloyError::SigningKey(format!("invalid PEM base64: {e}")))?,
        );
        // RFC 8410 Ed25519 PKCS#8 v1 DER is 48 bytes with the 32-byte seed in the final 32 bytes
        // preceded by OID 1.3.101.112 (`06 03 2B 65 70`) and OCTET STRING header `04 22 04 20`.
        if der.len() < 34 {
            return Err(SuperalloyError::SigningKey(format!(
                "Ed25519 PKCS#8 DER too short ({} bytes)",
                der.len()
            )));
        }
        // Locate RFC 8410 curvePrivateKey tag `04 20` followed by 32 bytes.
        let seed_slice =
            if der.len() >= 48 && der[der.len() - 34] == 0x04 && der[der.len() - 33] == 0x20 {
                &der[der.len() - 32..]
            } else if der.len() == 32 {
                &der[..]
            } else {
                return Err(SuperalloyError::SigningKey(
                    "unrecognized Ed25519 PKCS#8 PEM structure".to_string(),
                ));
            };
        let mut seed = Zeroizing::new([0u8; 32]);
        seed.copy_from_slice(seed_slice);
        return Ok(SigningKey::from_bytes(&seed));
    }

    let bytes = Zeroizing::new(hex::decode(trimmed).map_err(|e| {
        SuperalloyError::SigningKey(format!(
            "key must be encrypted PEM, legacy Ed25519 PKCS#8 PEM, or 64-char hex seed: {e}"
        ))
    })?);
    let mut seed = Zeroizing::new([0u8; 32]);
    let arr: &[u8; 32] = bytes.as_slice().try_into().map_err(|_| {
        SuperalloyError::SigningKey(format!(
            "hex signing key must be 32 bytes, got {}",
            bytes.len()
        ))
    })?;
    seed.copy_from_slice(arr);
    Ok(SigningKey::from_bytes(&seed))
}

/// Encode an Ed25519 [`SigningKey`] as standard RFC 8410 PKCS#8 PEM (legacy plaintext format).
pub fn encode_signing_key_pem(key: &SigningKey) -> String {
    let mut der = Zeroizing::new(Vec::with_capacity(48));
    der.extend_from_slice(&PKCS8_ED25519_PREFIX);
    der.extend_from_slice(key.as_bytes());
    let b64 = base64::engine::general_purpose::STANDARD.encode(der.as_slice());
    format!("-----BEGIN PRIVATE KEY-----\n{b64}\n-----END PRIVATE KEY-----\n")
}

/// Parse a 32-byte Ed25519 public key from 64-char hex or SubjectPublicKeyInfo PEM.
pub fn parse_public_key(input: &str) -> Result<[u8; 32], SuperalloyError> {
    let trimmed = input.trim();
    if trimmed.contains("BEGIN PUBLIC KEY") {
        let b64: String = trimmed
            .lines()
            .filter(|l| !l.trim().starts_with("-----"))
            .map(str::trim)
            .collect();
        let der = base64::engine::general_purpose::STANDARD
            .decode(&b64)
            .map_err(|e| SuperalloyError::Trust(format!("invalid public key PEM base64: {e}")))?;
        if der.len() < 32 {
            return Err(SuperalloyError::Trust("public key DER too short".to_string()));
        }
        let raw: [u8; 32] = der[der.len() - 32..].try_into().unwrap();
        let _ = VerifyingKey::from_bytes(&raw)
            .map_err(|e| SuperalloyError::Trust(format!("invalid Ed25519 public key: {e}")))?;
        return Ok(raw);
    }
    let bytes = hex::decode(trimmed)
        .map_err(|e| SuperalloyError::Trust(format!("invalid public key hex: {e}")))?;
    let raw: [u8; 32] = bytes.as_slice().try_into().map_err(|_| {
        SuperalloyError::Trust(format!("public key must be 32 bytes, got {}", bytes.len()))
    })?;
    let _ = VerifyingKey::from_bytes(&raw)
        .map_err(|e| SuperalloyError::Trust(format!("invalid Ed25519 public key: {e}")))?;
    Ok(raw)
}
