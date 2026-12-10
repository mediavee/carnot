//! `reqwest` client construction shared by every HTTP caller (`http` feature).

/// Builds the client `make` configures. Where the platform may ship without a system root store
/// (minimal Linux images), a failed build is retried with the bundled Mozilla `WebPKI` roots;
/// Apple and Windows always have a system store, so the bundle is not compiled in there.
pub fn build_client(make: impl Fn() -> reqwest::ClientBuilder) -> reqwest::Result<reqwest::Client> {
    let built = make().build();
    #[cfg(not(any(target_vendor = "apple", windows)))]
    if built.is_err() {
        let roots: Vec<reqwest::Certificate> = webpki_root_certs::TLS_SERVER_ROOT_CERTS
            .iter()
            .filter_map(|der| reqwest::Certificate::from_der(der.as_ref()).ok())
            .collect();
        return make().tls_certs_only(roots).build();
    }
    built
}
