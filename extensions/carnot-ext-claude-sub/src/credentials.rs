//! Opt-in reuse of an existing Claude Code sign-in (`~/.claude/.credentials.json` and, on macOS,
//! the login keychain via `/usr/bin/security`).
//!
//! Credentials stay in Claude Code's own store (never copied into `~/.carnot/auth.json`).
//! Refresh runs under an exclusive file lock (`<credentials_file>.lock`) after re-reading the
//! source so rotated refresh tokens from Claude Code or another Carnot process are respected,
//! and writes rotated tokens back in place so Claude Code keeps working.
//!
//! Nothing here is reachable unless the caller explicitly constructs a [`ClaudeCodeSource`] and
//! registers it with [`crate::register`] or [`crate::register_catalog`]: no default location is
//! ever read implicitly.

use carnot_ai::catalog::DynamicAuthSource;
use carnot_ai::{BoxFuture, build_http_client_for_url};
use carnot_core::{CarnotError, Result};
use serde_json::Value;
use std::fmt;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::process::Command;
use tokio::sync::Mutex;
use uuid::Uuid;

const PROVIDER: &str = "claude-sub";

fn oauth_err(provider: &str, message: String) -> CarnotError {
    CarnotError::Provider {
        provider: provider.to_string(),
        message,
        retryable: false,
        retry_after_ms: None,
    }
}

fn encode_form(pairs: &[(String, String)]) -> String {
    let mut ser = url::form_urlencoded::Serializer::new(String::new());
    for (k, v) in pairs {
        ser.append_pair(k, v);
    }
    ser.finish()
}
const FILE_SOURCE: &str = "file";
const PRIMARY_SERVICE: &str = "Claude Code-credentials";
#[cfg(not(test))]
const SECURITY_BIN: &str = "/usr/bin/security";
const DEFAULT_TOKEN_URL: &str = "https://claude.ai/v1/oauth/token";
const DEFAULT_CLIENT_ID: &str = "9d1c250a-e61b-44d9-88ed-5944d1962f5e";
/// Refresh when the access token has under a minute left.
const REFRESH_MARGIN_MS: i64 = 60_000;
/// Observed Claude token lifetime used when the refresh response omits `expires_in`.
const DEFAULT_LIFETIME_SECS: i64 = 36_000;
const KEYCHAIN_READ_TIMEOUT: Duration = Duration::from_secs(2);
const KEYCHAIN_LIST_TIMEOUT: Duration = Duration::from_secs(5);
const CLI_REFRESH_TIMEOUT: Duration = Duration::from_secs(60);
const CLI_REFRESH_ATTEMPTS: u32 = 2;
const REFRESH_REQUEST_TIMEOUT: Duration = Duration::from_secs(15);

/// Secret-safe inspection metadata returned by [`ClaudeCodeSource::inspect_sync`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClaudeCodeInspection {
    /// Keychain service name (e.g. `Claude Code-credentials`) or `"file"`.
    pub source: String,
    /// Expiry timestamp in milliseconds since the Unix epoch.
    pub expires_at_ms: i64,
}

impl ClaudeCodeInspection {
    pub fn is_expired(&self) -> bool {
        self.expires_at_ms <= now_millis()
    }

    pub fn seconds_until_expiry(&self) -> i64 {
        (self.expires_at_ms.saturating_sub(now_millis())) / 1_000
    }
}

/// Opt-in credential source reusing an existing Claude Code sign-in.
pub struct ClaudeCodeSource {
    credentials_file: Option<PathBuf>,
    security_bin: Option<PathBuf>,
    account: Option<String>,
    claude_bin: Option<PathBuf>,
    token_url: String,
    client_id: String,
    accounts: Mutex<Option<Vec<Account>>>,
}

impl fmt::Debug for ClaudeCodeSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClaudeCodeSource")
            .field("credentials_file", &self.credentials_file)
            .field("keychain", &self.security_bin.is_some())
            .field("account", &self.account)
            .finish_non_exhaustive()
    }
}

impl DynamicAuthSource for ClaudeCodeSource {
    fn name(&self) -> &'static str {
        crate::CLAUDE_CODE_AUTH_NAME
    }

    fn inspect_label(&self) -> Option<String> {
        self.inspect_sync()
            .map(|info| format!("claude-code:{}", info.source))
    }

    fn access_token<'a>(
        &'a self,
        rejected_token: Option<&'a str>,
    ) -> BoxFuture<'a, Result<String>> {
        Box::pin(async move { ClaudeCodeSource::access_token(self, rejected_token).await })
    }
}

impl ClaudeCodeSource {
    /// Reads credentials from `path` (`~/.claude/.credentials.json` in a default install).
    ///
    /// Falling back to `claude -p` when direct refresh fails is enabled outside crate unit tests.
    #[must_use]
    pub fn from_credentials_file(path: impl Into<PathBuf>) -> Self {
        Self {
            credentials_file: Some(path.into()),
            security_bin: None,
            account: None,
            claude_bin: (!cfg!(test)).then(|| PathBuf::from("claude")),
            token_url: DEFAULT_TOKEN_URL.to_owned(),
            client_id: DEFAULT_CLIENT_ID.to_owned(),
            accounts: Mutex::new(None),
        }
    }

    /// The default `~/.claude/.credentials.json` file and, on macOS, the login keychain.
    /// Returns `None` when `HOME` / `USERPROFILE` is unset.
    #[must_use]
    pub fn default_locations() -> Option<Self> {
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
        let source = Self::from_credentials_file(
            PathBuf::from(home)
                .join(".claude")
                .join(".credentials.json"),
        );
        Some(if cfg!(target_os = "macos") {
            source.with_macos_keychain()
        } else {
            source
        })
    }

    /// Also reads macOS login keychain entries (`Claude Code-credentials*`) via `/usr/bin/security`.
    /// Ignored on non-macOS platforms. Keychain entries take precedence over the credentials file.
    ///
    /// # Panics
    ///
    /// Panics inside this crate's unit tests to prevent tests from touching the real macOS keychain.
    #[must_use]
    pub fn with_macos_keychain(self) -> Self {
        #[cfg(test)]
        {
            let _ = self;
            panic!("unit tests must inject a fake `security` binary, never the real keychain");
        }
        #[cfg(not(test))]
        {
            let mut source = self;
            source.security_bin = cfg!(target_os = "macos").then(|| PathBuf::from(SECURITY_BIN));
            source
        }
    }

    /// Selects a specific account when several exist (a keychain service name, or `"file"`).
    #[must_use]
    pub fn with_account(mut self, account: impl Into<String>) -> Self {
        self.account = Some(account.into());
        self
    }

    /// Disables the `claude -p` CLI fallback when direct OAuth refresh fails.
    #[must_use]
    pub fn without_cli_refresh(mut self) -> Self {
        self.claude_bin = None;
        self
    }

    /// Overrides the OAuth refresh token endpoint URL (primarily for tests).
    #[must_use]
    pub fn with_token_url(mut self, url: impl Into<String>) -> Self {
        self.token_url = url.into();
        self
    }

    /// Overrides the `security` helper binary path (primarily for tests).
    #[must_use]
    pub fn with_security_bin(mut self, path: impl Into<PathBuf>) -> Self {
        self.security_bin = Some(path.into());
        self
    }

    /// Synchronously inspects whether a Claude Code sign-in is present without refreshing or writing.
    pub fn inspect_sync(&self) -> Option<ClaudeCodeInspection> {
        let accounts = self.read_accounts_sync();
        let idx = self.active_index(&accounts)?;
        let acct = &accounts[idx];
        Some(ClaudeCodeInspection {
            source: acct.source.clone(),
            expires_at_ms: acct.credentials.expires_at,
        })
    }

    /// Returns a live access token, proactively refreshing when within 60 seconds of expiry
    /// or reactively when `rejected_token` matches the currently cached access token (after HTTP 401).
    pub async fn access_token(&self, rejected_token: Option<&str>) -> Result<String> {
        let mut accounts = self.accounts.lock().await;
        if accounts.is_none() {
            *accounts = Some(self.read_accounts_async().await?);
        }
        let Some(list) = accounts.as_mut() else {
            return Err(oauth_err(
                PROVIDER,
                "no Claude Code credentials found".into(),
            ));
        };
        let Some(index) = self.active_index(list) else {
            return Err(oauth_err(
                PROVIDER,
                "no Claude Code credentials found; run `claude` to sign in or `carnot auth login anthropic`"
                    .into(),
            ));
        };
        let account = &mut list[index];

        let force = rejected_token.is_some();
        let usable = |creds: &ClaudeCredentials| {
            is_fresh(creds) && rejected_token.is_none_or(|bad| creds.access_token != bad)
        };

        // File reads are cheap on every call; keychain is re-read only on forced refresh or expiry.
        if (force || account.source == FILE_SOURCE)
            && let Some(reread) = self.read_source_async(&account.source).await?
        {
            account.credentials = reread;
        }
        if usable(&account.credentials) {
            return Ok(account.credentials.access_token.clone());
        }

        let lock = self.acquire_refresh_lock().await?;
        // Claude Code or another Carnot process may have renewed the sign-in since we last read it;
        // refreshing with an already-rotated refresh token would fail.
        if let Some(reread) = self.read_source_async(&account.source).await? {
            account.credentials = reread;
        }
        if usable(&account.credentials) {
            return Ok(account.credentials.access_token.clone());
        }

        tracing::debug!(source = %account.source, "refreshing Claude Code sign-in");
        if let Some(fresh) = self.refresh_and_write_back(account).await
            && rejected_token.is_none_or(|bad| fresh.access_token != bad)
        {
            account.credentials = fresh.clone();
            return Ok(fresh.access_token);
        }

        // `claude -p` can take up to a minute and uses Claude Code's own lock.
        drop(lock);
        let renewed = self.renew_through_cli(account, rejected_token).await?;
        account.credentials = renewed.clone();
        Ok(renewed.access_token)
    }

    async fn acquire_refresh_lock(&self) -> Result<Option<FileLockGuard>> {
        let Some(ref creds_path) = self.credentials_file else {
            return Ok(None);
        };
        let mut lock_os = creds_path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);
        let guard = tokio::task::spawn_blocking(move || acquire_file_lock(&lock_path))
            .await
            .map_err(|e| oauth_err(PROVIDER, format!("Claude Code lock join error: {e}")))??;
        Ok(Some(guard))
    }

    async fn refresh_and_write_back(&self, account: &Account) -> Option<ClaudeCredentials> {
        let current = &account.credentials;
        if current.refresh_token.is_empty() {
            return None;
        }
        match self.refresh_directly(&current.refresh_token).await {
            Some(fresh) if is_fresh(&fresh) => {
                if !self.write_back(&account.source, &fresh).await {
                    tracing::warn!(
                        source = %account.source,
                        "could not write refreshed Claude Code credentials back to store"
                    );
                }
                Some(fresh)
            }
            _ => {
                tracing::debug!("direct Claude Code token refresh failed");
                None
            }
        }
    }

    async fn renew_through_cli(
        &self,
        account: &Account,
        rejected_token: Option<&str>,
    ) -> Result<ClaudeCredentials> {
        if self.claude_bin.is_some() {
            self.refresh_through_cli().await;
            if let Some(reread) = self.read_source_async(&account.source).await?
                && is_fresh(&reread)
                && rejected_token.is_none_or(|bad| reread.access_token != bad)
            {
                return Ok(reread);
            }
        }
        Err(CarnotError::Provider {
            provider: PROVIDER.into(),
            message: "Claude Code sign-in expired and could not be renewed; run `claude` to sign in again or `carnot auth login anthropic`".into(),
            retryable: false,
            retry_after_ms: None,
        })
    }

    fn active_index(&self, accounts: &[Account]) -> Option<usize> {
        self.account
            .as_deref()
            .and_then(|wanted| accounts.iter().position(|a| a.source == wanted))
            .or_else(|| (!accounts.is_empty()).then_some(0))
    }

    fn read_accounts_sync(&self) -> Vec<Account> {
        let mut accounts = Vec::new();
        if let Some(ref security) = self.security_bin {
            for service in list_keychain_services_sync(security) {
                if let Ok(Some(raw)) = read_keychain_service_sync(security, &service)
                    && let Some(credentials) = parse_credentials(&raw)
                {
                    accounts.push(Account {
                        source: service,
                        credentials,
                    });
                }
            }
        }
        if accounts.is_empty()
            && let Some(credentials) = self.read_file_sync()
        {
            accounts.push(Account {
                source: FILE_SOURCE.to_owned(),
                credentials,
            });
        }
        accounts
    }

    async fn read_accounts_async(&self) -> Result<Vec<Account>> {
        let mut accounts = Vec::new();
        if let Some(ref security) = self.security_bin {
            for service in list_keychain_services(security).await {
                if let Some(raw) = read_keychain_service(security, &service).await?
                    && let Some(credentials) = parse_credentials(&raw)
                {
                    accounts.push(Account {
                        source: service,
                        credentials,
                    });
                }
            }
        }
        if accounts.is_empty()
            && let Some(credentials) = self.read_file_async().await
        {
            accounts.push(Account {
                source: FILE_SOURCE.to_owned(),
                credentials,
            });
        }
        Ok(accounts)
    }

    async fn read_source_async(&self, source: &str) -> Result<Option<ClaudeCredentials>> {
        if source == FILE_SOURCE {
            return Ok(self.read_file_async().await);
        }
        let Some(ref security) = self.security_bin else {
            return Ok(None);
        };
        Ok(read_keychain_service(security, source)
            .await?
            .and_then(|raw| parse_credentials(&raw)))
    }

    fn read_file_sync(&self) -> Option<ClaudeCredentials> {
        let raw = std::fs::read_to_string(self.credentials_file.as_ref()?).ok()?;
        parse_credentials(&raw)
    }

    async fn read_file_async(&self) -> Option<ClaudeCredentials> {
        let raw = tokio::fs::read_to_string(self.credentials_file.as_ref()?)
            .await
            .ok()?;
        parse_credentials(&raw)
    }

    async fn refresh_directly(&self, refresh_token: &str) -> Option<ClaudeCredentials> {
        let form = [
            ("grant_type".to_owned(), "refresh_token".to_owned()),
            ("client_id".to_owned(), self.client_id.clone()),
            ("refresh_token".to_owned(), refresh_token.to_owned()),
        ];
        let client = build_http_client_for_url(&self.token_url);
        let resp = client
            .post(&self.token_url)
            .timeout(REFRESH_REQUEST_TIMEOUT)
            .header("accept", "application/json")
            .header("content-type", "application/x-www-form-urlencoded")
            .body(encode_form(&form))
            .send()
            .await
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let body: Value = resp.json().await.ok()?;
        parse_oauth_response(&body, refresh_token, now_millis())
    }

    async fn refresh_through_cli(&self) {
        let Some(ref claude) = self.claude_bin else {
            return;
        };
        for attempt in 1..=CLI_REFRESH_ATTEMPTS {
            let mut command = Command::new(claude);
            command
                .args(["-p", ".", "--model", "haiku"])
                .env("TERM", "dumb")
                .current_dir(std::env::temp_dir())
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .kill_on_drop(true);
            let outcome = tokio::time::timeout(CLI_REFRESH_TIMEOUT, command.status()).await;
            if matches!(outcome, Ok(Ok(status)) if status.success()) {
                return;
            }
            tracing::debug!(attempt, "claude CLI refresh attempt failed");
        }
    }

    async fn write_back(&self, source: &str, credentials: &ClaudeCredentials) -> bool {
        if source == FILE_SOURCE {
            let Some(path) = self.credentials_file.clone() else {
                return false;
            };
            return write_back_file(&path, credentials).await.is_some();
        }
        let Some(ref security) = self.security_bin else {
            return false;
        };
        write_back_keychain(security, source, credentials)
            .await
            .is_some()
    }
}

struct Account {
    source: String,
    credentials: ClaudeCredentials,
}

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct ClaudeCredentials {
    pub(crate) access_token: String,
    pub(crate) refresh_token: String,
    pub(crate) expires_at: i64,
}

impl fmt::Debug for ClaudeCredentials {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ClaudeCredentials")
            .field("expires_at", &self.expires_at)
            .finish_non_exhaustive()
    }
}

fn now_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .ok()
        .and_then(|d| i64::try_from(d.as_millis()).ok())
        .unwrap_or(0)
}

fn is_fresh(credentials: &ClaudeCredentials) -> bool {
    credentials.expires_at > now_millis().saturating_add(REFRESH_MARGIN_MS)
}

/// Parses a Claude Code credentials blob (`{"claudeAiOauth":{...}}` or bare object).
/// Entries holding only MCP server OAuth credentials are ignored.
pub(crate) fn parse_credentials(raw: &str) -> Option<ClaudeCredentials> {
    let parsed: Value = serde_json::from_str(raw).ok()?;
    let data = parsed.get("claudeAiOauth").unwrap_or(&parsed);
    let access_token = data.get("accessToken")?.as_str()?;
    let refresh_token = data.get("refreshToken")?.as_str()?;
    let expires_at = data.get("expiresAt")?.as_f64()?;
    if !expires_at.is_finite() {
        return None;
    }
    Some(ClaudeCredentials {
        access_token: access_token.to_owned(),
        refresh_token: refresh_token.to_owned(),
        expires_at: expires_at as i64,
    })
}

/// Parses a token refresh response. Missing `refresh_token` preserves `current_refresh_token`;
/// missing `expires_in` defaults to 10 hours.
pub(crate) fn parse_oauth_response(
    body: &Value,
    current_refresh_token: &str,
    now_ms: i64,
) -> Option<ClaudeCredentials> {
    let access_token = body
        .get("access_token")?
        .as_str()
        .filter(|t| !t.is_empty())?;
    let lifetime = body
        .get("expires_in")
        .and_then(Value::as_i64)
        .unwrap_or(DEFAULT_LIFETIME_SECS);
    Some(ClaudeCredentials {
        access_token: access_token.to_owned(),
        refresh_token: body
            .get("refresh_token")
            .and_then(Value::as_str)
            .filter(|t| !t.is_empty())
            .unwrap_or(current_refresh_token)
            .to_owned(),
        expires_at: now_ms.saturating_add(lifetime.saturating_mul(1_000)),
    })
}

/// Replaces `accessToken`, `refreshToken`, and `expiresAt` in an existing credentials blob,
/// preserving all unrelated fields.
pub(crate) fn update_credential_blob(existing: &str, new: &ClaudeCredentials) -> Option<String> {
    let mut parsed: Value = serde_json::from_str(existing).ok()?;
    let target = if parsed.get("claudeAiOauth").is_some() {
        parsed.get_mut("claudeAiOauth")?
    } else {
        &mut parsed
    };
    let object = target.as_object_mut()?;
    object.insert("accessToken".into(), new.access_token.clone().into());
    object.insert("refreshToken".into(), new.refresh_token.clone().into());
    object.insert("expiresAt".into(), new.expires_at.into());
    serde_json::to_string(&parsed).ok()
}

struct FileLockGuard {
    file: std::fs::File,
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        let _ = self.file.unlock();
    }
}

fn acquire_file_lock(lock_path: &Path) -> Result<FileLockGuard> {
    if let Some(parent) = lock_path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| {
            oauth_err(
                PROVIDER,
                format!("failed to create lock directory {}: {e}", parent.display()),
            )
        })?;
    }
    #[cfg(unix)]
    let file = {
        use std::os::unix::fs::OpenOptionsExt;
        std::fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .mode(0o600)
            .open(lock_path)
    }
    .map_err(|e| {
        oauth_err(
            PROVIDER,
            format!("failed to open lock file {}: {e}", lock_path.display()),
        )
    })?;
    #[cfg(not(unix))]
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(lock_path)
        .map_err(|e| {
            oauth_err(
                PROVIDER,
                format!("failed to open lock file {}: {e}", lock_path.display()),
            )
        })?;

    file.lock().map_err(|e| {
        oauth_err(
            PROVIDER,
            format!("failed to lock {}: {e}", lock_path.display()),
        )
    })?;
    Ok(FileLockGuard { file })
}

fn write_atomic_private(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("tmp.{}", Uuid::new_v4()));
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::OpenOptionsExt;
        let mut f = std::fs::OpenOptions::new()
            .create_new(true)
            .write(true)
            .mode(0o600)
            .open(&tmp)?;
        if let Err(e) = f.write_all(bytes) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        let _ = f.sync_all();
    }
    #[cfg(not(unix))]
    {
        if let Err(e) = std::fs::write(&tmp, bytes) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

async fn write_back_file(path: &Path, credentials: &ClaudeCredentials) -> Option<()> {
    let raw = tokio::fs::read_to_string(path).await.ok()?;
    let updated = update_credential_blob(&raw, credentials)?;
    let path = path.to_owned();
    tokio::task::spawn_blocking(move || write_atomic_private(&path, updated.as_bytes()))
        .await
        .ok()?
        .ok()
}

enum SecurityFailure {
    Timeout,
    Spawn,
}

async fn security_async(
    bin: &Path,
    args: &[&str],
    timeout: Duration,
) -> std::result::Result<std::process::Output, SecurityFailure> {
    let mut command = Command::new(bin);
    command
        .args(args)
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    match tokio::time::timeout(timeout, command.output()).await {
        Err(_) => Err(SecurityFailure::Timeout),
        Ok(Err(_)) => Err(SecurityFailure::Spawn),
        Ok(Ok(output)) => Ok(output),
    }
}

fn security_sync(
    bin: &Path,
    args: &[&str],
    timeout: Duration,
) -> std::result::Result<std::process::Output, SecurityFailure> {
    let mut child = std::process::Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|_| SecurityFailure::Spawn)?;
    let deadline = Instant::now() + timeout;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => {
                return child.wait_with_output().map_err(|_| SecurityFailure::Spawn);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(SecurityFailure::Timeout);
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(SecurityFailure::Spawn);
            }
        }
    }
}

fn parse_keychain_services(dump: &str) -> Vec<String> {
    let mut services: Vec<String> = Vec::new();
    let needle = format!("\"{PRIMARY_SERVICE}");
    for (at, _) in dump.match_indices(&needle) {
        let rest = &dump[at + 1..];
        let name = rest.split('"').next().unwrap_or_default();
        if is_claude_service(name) && !services.iter().any(|s| s == name) {
            services.push(name.to_owned());
        }
    }
    services.sort_by_key(|s| s != PRIMARY_SERVICE);
    services
}

/// Matches `Claude Code-credentials` optionally followed by `-<lowercase-hex>`.
pub(crate) fn is_claude_service(name: &str) -> bool {
    name.strip_prefix(PRIMARY_SERVICE).is_some_and(|rest| {
        rest.is_empty()
            || rest.strip_prefix('-').is_some_and(|hex| {
                !hex.is_empty() && hex.chars().all(|c| matches!(c, '0'..='9' | 'a'..='f'))
            })
    })
}

async fn list_keychain_services(bin: &Path) -> Vec<String> {
    match security_async(bin, &["dump-keychain"], KEYCHAIN_LIST_TIMEOUT).await {
        Ok(output) => parse_keychain_services(&String::from_utf8_lossy(&output.stdout)),
        Err(_) => vec![PRIMARY_SERVICE.to_owned()],
    }
}

fn list_keychain_services_sync(bin: &Path) -> Vec<String> {
    match security_sync(bin, &["dump-keychain"], KEYCHAIN_LIST_TIMEOUT) {
        Ok(output) => parse_keychain_services(&String::from_utf8_lossy(&output.stdout)),
        Err(_) => vec![PRIMARY_SERVICE.to_owned()],
    }
}

fn interpret_keychain_read(
    outcome: std::result::Result<std::process::Output, SecurityFailure>,
) -> Result<Option<String>> {
    let fail = |reason: String| oauth_err(PROVIDER, format!("Claude Code keychain read: {reason}"));
    match outcome {
        Err(SecurityFailure::Timeout) => Err(fail(
            "timed out; restarting Keychain Access can help on recent macOS".into(),
        )),
        Err(SecurityFailure::Spawn) => Err(fail("the `security` tool could not be run".into())),
        Ok(output) if output.status.success() => Ok(Some(
            String::from_utf8_lossy(&output.stdout).trim().to_owned(),
        )),
        Ok(output) => match output.status.code() {
            Some(44) => Ok(None),
            Some(36) => Err(fail(
                "the keychain is locked; unlock it with `security unlock-keychain`".into(),
            )),
            Some(128) => Err(fail("keychain access was denied".into())),
            other => Err(fail(format!("`security` exited with status {other:?}"))),
        },
    }
}

async fn read_keychain_service(bin: &Path, service: &str) -> Result<Option<String>> {
    interpret_keychain_read(
        security_async(
            bin,
            &["find-generic-password", "-s", service, "-w"],
            KEYCHAIN_READ_TIMEOUT,
        )
        .await,
    )
}

fn read_keychain_service_sync(bin: &Path, service: &str) -> Result<Option<String>> {
    interpret_keychain_read(security_sync(
        bin,
        &["find-generic-password", "-s", service, "-w"],
        KEYCHAIN_READ_TIMEOUT,
    ))
}

async fn keychain_account(bin: &Path, service: &str) -> Option<String> {
    let output = security_async(
        bin,
        &["find-generic-password", "-s", service],
        KEYCHAIN_READ_TIMEOUT,
    )
    .await
    .ok()?;
    let text = String::from_utf8_lossy(&output.stdout);
    let (_, rest) = text.split_once("\"acct\"<blob>=\"")?;
    Some(rest.split('"').next()?.to_owned())
}

async fn write_back_keychain(
    bin: &Path,
    service: &str,
    credentials: &ClaudeCredentials,
) -> Option<()> {
    let raw = read_keychain_service(bin, service).await.ok()??;
    let updated = update_credential_blob(&raw, credentials)?;
    let account = keychain_account(bin, service)
        .await
        .unwrap_or_else(|| service.to_owned());
    let output = security_async(
        bin,
        &[
            "add-generic-password",
            "-s",
            service,
            "-a",
            &account,
            "-w",
            &updated,
            "-U",
        ],
        KEYCHAIN_READ_TIMEOUT,
    )
    .await
    .ok()?;
    output.status.success().then_some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn blob(access: &str, expires_at: i64) -> String {
        json!({
            "claudeAiOauth": {
                "accessToken": access,
                "refreshToken": "R1",
                "expiresAt": expires_at,
                "subscriptionType": "max"
            },
            "other": 1
        })
        .to_string()
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("carnot-cc-{tag}-{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    async fn spawn_mock_token_server(
        responses: Vec<(u16, &'static str)>,
    ) -> (
        String,
        std::sync::Arc<std::sync::Mutex<Vec<String>>>,
        tokio::task::JoinHandle<()>,
    ) {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.expect("bind");
        let addr = listener.local_addr().expect("addr");
        let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let cap_clone = std::sync::Arc::clone(&captured);
        let handle = tokio::spawn(async move {
            for (status, body) in responses {
                let (mut stream, _) = listener.accept().await.expect("accept");
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).await.expect("read");
                let req = String::from_utf8_lossy(&buf[..n]).into_owned();
                cap_clone.lock().expect("lock").push(req);
                let reason = if status == 200 { "OK" } else { "Bad Request" };
                let resp = format!(
                    "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(resp.as_bytes()).await.expect("write");
            }
        });
        (format!("http://{addr}/v1/oauth/token"), captured, handle)
    }

    #[test]
    fn blobs_parse_in_both_shapes_and_skip_mcp_only_entries() {
        let wrapped = parse_credentials(&blob("A", 5)).expect("wrapped");
        assert_eq!(
            (wrapped.access_token.as_str(), wrapped.expires_at),
            ("A", 5),
            "wrapped claudeAiOauth blob"
        );
        let bare = parse_credentials(r#"{"accessToken":"B","refreshToken":"r","expiresAt":9}"#)
            .expect("bare");
        assert_eq!(bare.access_token, "B", "bare credential blob");
        assert!(
            parse_credentials(r#"{"mcpOAuth":{"x":{}}}"#).is_none(),
            "mcp-only entry must be skipped"
        );
        assert!(
            parse_credentials(r#"{"claudeAiOauth":{"accessToken":"A"}}"#).is_none(),
            "incomplete blob must be skipped"
        );
        assert!(parse_credentials("nope").is_none(), "invalid JSON skipped");
    }

    #[test]
    fn oauth_response_defaults_and_rotation() {
        let ten_hours =
            parse_oauth_response(&json!({"access_token": "n"}), "old", 1_000).expect("defaults");
        assert_eq!(ten_hours.refresh_token, "old", "keeps prior refresh token");
        assert_eq!(
            ten_hours.expires_at,
            1_000 + 36_000 * 1_000,
            "defaults to 10h expiry"
        );
        let rotated = parse_oauth_response(
            &json!({"access_token": "n", "refresh_token": "new", "expires_in": 60}),
            "old",
            0,
        )
        .expect("rotated");
        assert_eq!(
            (rotated.refresh_token.as_str(), rotated.expires_at),
            ("new", 60_000),
            "uses rotated refresh token and expires_in"
        );
        assert!(
            parse_oauth_response(&json!({"refresh_token": "x"}), "old", 0).is_none(),
            "missing access_token returns None"
        );
    }

    #[test]
    fn blob_update_preserves_unrelated_fields() {
        let new = ClaudeCredentials {
            access_token: "N".into(),
            refresh_token: "NR".into(),
            expires_at: 7,
        };
        let updated: Value = serde_json::from_str(
            &update_credential_blob(&blob("A", 5), &new).expect("update blob"),
        )
        .expect("parse updated");
        assert_eq!(updated["claudeAiOauth"]["accessToken"], "N", "accessToken");
        assert_eq!(
            updated["claudeAiOauth"]["subscriptionType"], "max",
            "subscriptionType preserved"
        );
        assert_eq!(updated["other"], 1, "unrelated root key preserved");
    }

    #[test]
    fn keychain_service_names() {
        assert!(
            is_claude_service("Claude Code-credentials"),
            "primary service"
        );
        assert!(
            is_claude_service("Claude Code-credentials-1a2b3c"),
            "hex-suffixed service"
        );
        assert!(
            !is_claude_service("Claude Code-credentials-XYZ"),
            "non-hex suffix rejected"
        );
        assert!(
            !is_claude_service("Claude Code-credentials-"),
            "empty suffix rejected"
        );
        assert!(!is_claude_service("Other"), "unrelated service rejected");
    }

    #[tokio::test]
    async fn fresh_file_credential_resolves_without_network() {
        let dir = temp_dir("fresh");
        let path = dir.join(".credentials.json");
        std::fs::write(&path, blob("sk-ant-oat01-A1", now_millis() + 3_600_000)).expect("write");
        let source =
            ClaudeCodeSource::from_credentials_file(&path).with_token_url("http://127.0.0.1:1");
        let insp = source.inspect_sync().expect("inspect");
        assert_eq!(insp.source, "file", "file source label");
        assert!(!insp.is_expired(), "not expired");
        let tok = source.access_token(None).await.expect("resolve");
        assert_eq!(tok, "sk-ant-oat01-A1", "returns fresh token");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn expiring_file_credential_refreshes_and_writes_back_privately() {
        let (url, captured, handle) = spawn_mock_token_server(vec![(
            200,
            r#"{"access_token":"sk-ant-oat01-A2","refresh_token":"R2","expires_in":3600}"#,
        )])
        .await;
        let dir = temp_dir("refresh");
        let path = dir.join(".credentials.json");
        std::fs::write(&path, blob("sk-ant-oat01-A1", now_millis() + 10_000)).expect("write");
        let source = ClaudeCodeSource::from_credentials_file(&path).with_token_url(url);

        let tok = source.access_token(None).await.expect("refresh");
        assert_eq!(tok, "sk-ant-oat01-A2", "refreshed token");
        let stored: Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("read back"))
                .expect("json");
        assert_eq!(
            stored["claudeAiOauth"]["accessToken"], "sk-ant-oat01-A2",
            "written back accessToken"
        );
        assert_eq!(
            stored["claudeAiOauth"]["refreshToken"], "R2",
            "written back refreshToken"
        );
        assert_eq!(
            stored["claudeAiOauth"]["subscriptionType"], "max",
            "unrelated fields preserved"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            assert_eq!(
                std::fs::metadata(&path).expect("meta").permissions().mode() & 0o777,
                0o600,
                "credentials file stays mode 0600"
            );
        }
        // Subsequent call must use cached fresh token without hitting network again.
        let tok2 = source.access_token(None).await.expect("second call");
        assert_eq!(tok2, "sk-ant-oat01-A2", "reuses refreshed token");
        assert_eq!(
            captured.lock().expect("lock").len(),
            1,
            "exactly one refresh HTTP call"
        );
        assert!(
            captured.lock().expect("lock")[0].contains("grant_type=refresh_token"),
            "form-urlencoded refresh body"
        );
        handle.await.expect("server");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn unrenewable_expired_sign_in_errors_without_leaking_tokens() {
        let (url, _, handle) =
            spawn_mock_token_server(vec![(400, r#"{"error":"invalid_grant"}"#)]).await;
        let dir = temp_dir("expired");
        let path = dir.join(".credentials.json");
        std::fs::write(&path, blob("SECRET_ACCESS", 1)).expect("write");
        let source = ClaudeCodeSource::from_credentials_file(&path).with_token_url(url);
        let err = source
            .access_token(None)
            .await
            .expect_err("must error")
            .to_string();
        assert!(
            err.contains("anthropic") && !err.contains("SECRET_ACCESS") && !err.contains("R1"),
            "error names provider without leaking tokens: {err}"
        );
        handle.await.expect("server");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn rejected_token_forces_refresh_even_when_fresh() {
        let (url, _, handle) = spawn_mock_token_server(vec![(
            200,
            r#"{"access_token":"sk-ant-oat01-A9","expires_in":3600}"#,
        )])
        .await;
        let dir = temp_dir("force");
        let path = dir.join(".credentials.json");
        std::fs::write(&path, blob("sk-ant-oat01-A1", now_millis() + 3_600_000)).expect("write");
        let source = ClaudeCodeSource::from_credentials_file(&path).with_token_url(url);
        assert_eq!(
            source.access_token(None).await.expect("initial"),
            "sk-ant-oat01-A1",
            "initial token"
        );
        assert_eq!(
            source
                .access_token(Some("sk-ant-oat01-A1"))
                .await
                .expect("forced refresh"),
            "sk-ant-oat01-A9",
            "rejected token triggers refresh"
        );
        handle.await.expect("server");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    fn fake_security(dir: &Path) -> (PathBuf, PathBuf) {
        use std::os::unix::fs::PermissionsExt as _;
        let item = dir.join("item.json");
        let script = dir.join("security");
        std::fs::write(
            &script,
            format!(
                r#"#!/bin/sh
case "$1" in
  dump-keychain) echo '    "svce"<blob>="Claude Code-credentials"'; echo '    "svce"<blob>="Unrelated"';;
  find-generic-password)
    if [ "$4" = "-w" ]; then cat '{item}'; else echo '    "acct"<blob>="someuser"'; fi;;
  add-generic-password) printf '%s' "$7" > '{item}';;
esac
"#,
                item = item.display()
            ),
        )
        .expect("write fake security");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake security");
        (script, item)
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn keychain_entries_win_and_refresh_updates_item_in_place() {
        let dir = temp_dir("kc");
        let (security, item) = fake_security(&dir);
        let file = dir.join(".credentials.json");
        std::fs::write(&file, blob("from-file", now_millis() + 3_600_000)).expect("write file");
        std::fs::write(&item, blob("from-kc-old", 1)).expect("write kc");

        let (url, _, handle) = spawn_mock_token_server(vec![(
            200,
            r#"{"access_token":"from-kc-new","refresh_token":"R-kc","expires_in":3600}"#,
        )])
        .await;
        let source = ClaudeCodeSource::from_credentials_file(&file)
            .with_security_bin(&security)
            .with_token_url(url);

        let insp = source.inspect_sync().expect("inspect kc");
        assert_eq!(
            insp.source, "Claude Code-credentials",
            "keychain wins over file"
        );
        let tok = source.access_token(None).await.expect("kc refresh");
        assert_eq!(tok, "from-kc-new", "refreshed keychain token");
        let stored: Value = serde_json::from_str(&std::fs::read_to_string(&item).expect("read kc"))
            .expect("parse kc");
        assert_eq!(
            stored["claudeAiOauth"]["accessToken"], "from-kc-new",
            "keychain item updated in place"
        );
        handle.await.expect("server");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[should_panic(expected = "unit tests must inject a fake `security` binary")]
    fn with_macos_keychain_panics_in_unit_tests() {
        let _ = ClaudeCodeSource::from_credentials_file("/nonexistent").with_macos_keychain();
    }
}
