//! Ed25519 signed capability grants and monotonic controller sets for multi-Mac `lattice`.

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::LatticeError;
use crate::topology::RankId;

/// Cryptographic domain separator for `lattice` signed grants.
pub const GRANT_SIGNATURE_DOMAIN: &[u8] = b"superalloy-lattice-grant-v1";

/// Cryptographic domain separator for monotonic controller-set updates.
pub const CONTROLLER_SET_DOMAIN: &[u8] = b"superalloy-lattice-controllers-v1";

/// Scoped operations authorized by a [`SignedGrant`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrantScope {
    Serve,
    Inspect,
    Prepare,
    Transfer,
}

/// Canonical capability claims covered by an Ed25519 grant signature.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrantClaims {
    pub grant_id: String,
    pub issuer_namespace: String,
    pub core_id_hex: String,
    pub world_size: u32,
    pub allowed_ranks: Vec<RankId>,
    pub scopes: Vec<GrantScope>,
    pub issued_at_unix_s: u64,
    pub expires_at_unix_s: u64,
}

impl GrantClaims {
    /// Validate structural invariants of the grant claims before signing or trusting.
    pub fn validate(&self) -> Result<(), LatticeError> {
        if self.grant_id.is_empty() {
            return Err(LatticeError::GrantVerification(
                "grant_id must be non-empty".to_string(),
            ));
        }
        if self.issuer_namespace.is_empty() {
            return Err(LatticeError::GrantVerification(
                "issuer_namespace must be non-empty".to_string(),
            ));
        }
        if self.world_size == 0 || !self.world_size.is_power_of_two() || self.world_size > 16 {
            return Err(LatticeError::GrantVerification(format!(
                "invalid grant world_size {}",
                self.world_size
            )));
        }
        if self.allowed_ranks.is_empty() {
            return Err(LatticeError::GrantVerification(
                "allowed_ranks must be non-empty".to_string(),
            ));
        }
        for r in &self.allowed_ranks {
            if r.0 >= self.world_size {
                return Err(LatticeError::GrantVerification(format!(
                    "allowed rank {} out of bounds for world_size {}",
                    r.0, self.world_size
                )));
            }
        }
        if self.scopes.is_empty() {
            return Err(LatticeError::GrantVerification(
                "scopes must be non-empty".to_string(),
            ));
        }
        if self.expires_at_unix_s <= self.issued_at_unix_s {
            return Err(LatticeError::GrantVerification(
                "expires_at_unix_s must be strictly greater than issued_at_unix_s".to_string(),
            ));
        }
        Ok(())
    }

    pub fn allows_rank(&self, rank: RankId) -> bool {
        self.allowed_ranks.contains(&rank)
    }

    pub fn allows_scope(&self, scope: GrantScope) -> bool {
        self.scopes.contains(&scope)
    }
}

/// Cryptographically signed Ed25519 capability grant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedGrant {
    /// Exact serialized JSON bytes of [`GrantClaims`] covered by the signature.
    pub claims_bytes: Vec<u8>,
    /// 32-byte SHA-256 fingerprint of the issuer's Ed25519 verifying key.
    pub signer_fingerprint: [u8; 32],
    /// 64-byte Ed25519 signature over `GRANT_SIGNATURE_DOMAIN || len || claims_bytes`.
    pub signature: Vec<u8>,
}

fn domain_payload(domain: &[u8], body_bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(domain.len() + 8 + body_bytes.len());
    out.extend_from_slice(domain);
    out.extend_from_slice(&(body_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(body_bytes);
    out
}

pub fn verifying_key_fingerprint(vk: &VerifyingKey) -> [u8; 32] {
    let digest = Sha256::digest(vk.as_bytes());
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

impl SignedGrant {
    /// Sign validated [`GrantClaims`] with an Ed25519 signing key.
    pub fn sign(signing_key: &SigningKey, claims: &GrantClaims) -> Result<Self, LatticeError> {
        claims.validate()?;
        let claims_bytes = serde_json::to_vec(claims)?;
        let payload = domain_payload(GRANT_SIGNATURE_DOMAIN, &claims_bytes);
        let sig = signing_key.sign(&payload).to_bytes().to_vec();
        let fp = verifying_key_fingerprint(&signing_key.verifying_key());
        Ok(Self {
            claims_bytes,
            signer_fingerprint: fp,
            signature: sig,
        })
    }

    /// Verify signature, signer fingerprint, structural validity, and wall-clock expiration.
    pub fn verify(
        &self,
        verifying_key: &VerifyingKey,
        now_unix_s: u64,
    ) -> Result<GrantClaims, LatticeError> {
        let expected_fp = verifying_key_fingerprint(verifying_key);
        if self.signer_fingerprint != expected_fp {
            return Err(LatticeError::GrantVerification(format!(
                "signer fingerprint mismatch: grant has {}, key has {}",
                hex::encode(self.signer_fingerprint),
                hex::encode(expected_fp)
            )));
        }
        let sig_arr: [u8; 64] = self.signature.as_slice().try_into().map_err(|_| {
            LatticeError::GrantVerification(format!(
                "invalid signature length {} (expected 64)",
                self.signature.len()
            ))
        })?;
        let sig = Signature::from_bytes(&sig_arr);
        let payload = domain_payload(GRANT_SIGNATURE_DOMAIN, &self.claims_bytes);
        verifying_key.verify(&payload, &sig).map_err(|e| {
            LatticeError::GrantVerification(format!("Ed25519 signature verification failed: {e}"))
        })?;

        let claims: GrantClaims = serde_json::from_slice(&self.claims_bytes)?;
        claims.validate()?;

        if now_unix_s >= claims.expires_at_unix_s {
            return Err(LatticeError::GrantExpired {
                now_unix_s,
                expires_at_unix_s: claims.expires_at_unix_s,
            });
        }
        if now_unix_s < claims.issued_at_unix_s {
            return Err(LatticeError::GrantVerification(format!(
                "grant not yet valid (now={now_unix_s}, issued_at={})",
                claims.issued_at_unix_s
            )));
        }
        Ok(claims)
    }

    /// Verify this grant against any authorized key in `controllers`.
    pub fn verify_with_controllers(
        &self,
        controllers: &ControllerSet,
        now_unix_s: u64,
    ) -> Result<GrantClaims, LatticeError> {
        let vk = controllers
            .find_key_by_fingerprint(&self.signer_fingerprint)
            .ok_or_else(|| {
                LatticeError::GrantVerification(format!(
                    "grant signer {} is not in controller set revision {}",
                    hex::encode(self.signer_fingerprint),
                    controllers.revision
                ))
            })?;
        self.verify(&vk, now_unix_s)
    }
}

/// Monotonic authorized controller key set for multi-Mac cluster administration.
///
/// Updates advance only when signed by a key present in the previously accepted revision and
/// carrying a strictly higher `revision` number, preventing replay or takeover by removed keys.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ControllerSet {
    pub revision: u64,
    /// Raw 32-byte Ed25519 verifying keys authorized to sign launch grants and set updates.
    pub verifying_keys: Vec<[u8; 32]>,
}

impl ControllerSet {
    pub fn validate(&self) -> Result<(), LatticeError> {
        if self.revision == 0 {
            return Err(LatticeError::GrantVerification(
                "controller set revision must be >= 1".to_string(),
            ));
        }
        if self.verifying_keys.is_empty() {
            return Err(LatticeError::GrantVerification(
                "controller set must contain at least one verifying key".to_string(),
            ));
        }
        for (idx, raw) in self.verifying_keys.iter().enumerate() {
            VerifyingKey::from_bytes(raw).map_err(|e| {
                LatticeError::GrantVerification(format!("invalid controller key at index {idx}: {e}"))
            })?;
        }
        Ok(())
    }

    pub fn contains_key(&self, vk: &VerifyingKey) -> bool {
        let target = vk.as_bytes();
        self.verifying_keys.iter().any(|k| k == target)
    }

    pub fn find_key_by_fingerprint(&self, fp: &[u8; 32]) -> Option<VerifyingKey> {
        for raw in &self.verifying_keys {
            if let Ok(vk) = VerifyingKey::from_bytes(raw)
                && &verifying_key_fingerprint(&vk) == fp
            {
                return Some(vk);
            }
        }
        None
    }
}

/// Signed envelope carrying a [`ControllerSet`] body verbatim as signed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SignedControllerSet {
    pub body_bytes: Vec<u8>,
    pub signer_key: [u8; 32],
    pub signature: Vec<u8>,
}

impl SignedControllerSet {
    pub fn sign(signing_key: &SigningKey, set: &ControllerSet) -> Result<Self, LatticeError> {
        set.validate()?;
        let body_bytes = serde_json::to_vec(set)?;
        let payload = domain_payload(CONTROLLER_SET_DOMAIN, &body_bytes);
        let signature = signing_key.sign(&payload).to_bytes().to_vec();
        Ok(Self {
            body_bytes,
            signer_key: signing_key.verifying_key().to_bytes(),
            signature,
        })
    }

    /// Verify a bootstrap or update controller-set record against an optional previous set.
    ///
    /// - Initial record (`previous == None`): signer must be listed in its own body.
    /// - Update record (`previous == Some(prev)`): signer must be in `prev` and `revision > prev.revision`.
    pub fn verify(&self, previous: Option<&ControllerSet>) -> Result<ControllerSet, LatticeError> {
        let signer_vk = VerifyingKey::from_bytes(&self.signer_key).map_err(|e| {
            LatticeError::GrantVerification(format!("invalid controller-set signer key: {e}"))
        })?;
        if let Some(prev) = previous
            && !prev.contains_key(&signer_vk)
        {
            return Err(LatticeError::GrantVerification(
                "controller-set update signer is not authorized in previous revision".to_string(),
            ));
        }
        let sig_arr: [u8; 64] = self.signature.as_slice().try_into().map_err(|_| {
            LatticeError::GrantVerification(format!(
                "invalid controller-set signature length {} (expected 64)",
                self.signature.len()
            ))
        })?;
        let sig = Signature::from_bytes(&sig_arr);
        let payload = domain_payload(CONTROLLER_SET_DOMAIN, &self.body_bytes);
        signer_vk.verify(&payload, &sig).map_err(|e| {
            LatticeError::GrantVerification(format!(
                "controller-set Ed25519 signature verification failed: {e}"
            ))
        })?;

        let set: ControllerSet = serde_json::from_slice(&self.body_bytes)?;
        set.validate()?;

        if let Some(prev) = previous {
            if set.revision <= prev.revision {
                return Err(LatticeError::GrantVerification(format!(
                    "controller-set revision {} is not strictly greater than previous {}",
                    set.revision, prev.revision
                )));
            }
        } else if !set.contains_key(&signer_vk) {
            return Err(LatticeError::GrantVerification(
                "bootstrap controller-set signer must be listed in its own key set".to_string(),
            ));
        }
        Ok(set)
    }
}
